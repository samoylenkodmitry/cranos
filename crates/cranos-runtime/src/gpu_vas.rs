#![forbid(unsafe_code)]
//! Per-client GPU Virtual Address Space (VAS) isolation, physical VRAM/sysmem confinement,
//! two-phase TLB invalidation fencing, and Turing 5-level `MMU VER2` PDE/PTE bitfield codecs.
//!
//! Pure `no_std + alloc` with zero `unsafe`:
//! - Gives every GPU client an isolated 49-bit virtual address space backed by a distinct root
//!   Page Directory Base (`pdb_phys`).
//! - Guarantees strictly disjoint physical VRAM/sysmem backing leases across clients (no shared
//!   writable mappings; cross-client sharing is allowed only when both sides explicitly opt into
//!   read-only sharing).
//! - Allocates non-overlapping aligned GPU VA ranges (`4 KiB`, `64 KiB`, `2 MiB`) with configurable
//!   guard gaps and validates every command/pushbuffer/shader/DMA access fail-closed.
//! - Enforces a two-phase unmap and TLB-invalidate fence (`begin_unmap` ->
//!   `confirm_tlb_invalidate`) before unmapped VA ranges or physical backing pages can be reused
//!   by any client, plus atomic client-death reclamation (`destroy_vas`) with zero leaks.

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

pub use crate::gpu_vas_domain::{
    ClientTeardownReceipt, DEFAULT_CLIENT_MAX_CHANNELS, DEFAULT_CLIENT_MAX_EXPORTS,
    DEFAULT_CLIENT_MAX_MAPPED_BYTES, DEFAULT_CLIENT_MAX_MAPPINGS, GmmuWalkFault, GmmuWalkResult,
    GpuChannelHandle, GpuClientQuota, GpuDomainError, GpuDomainTelemetry, GpuExportGrantId,
    GpuVasToken, PerClientGpuVasDomain, TuringGmmuTablePool,
};

/// Turing `MMU VER2` supports 49-bit virtual addresses (`[0 .. 1 << 49)`).
pub const TURING_VA_BITS: u32 = 49;
/// Exclusive upper bound of a Turing 49-bit GPU virtual address.
pub const TURING_VA_LIMIT: u64 = 1u64 << TURING_VA_BITS;
/// Exclusive upper bound of a 52-bit hardware physical address encodable in Turing PDE/PTE fields.
pub const TURING_PA_LIMIT: u64 = 1u64 << 52;

/// 64 GiB base of the 512 MiB server-reserved PDE window shared with GSP firmware.
pub const GPU_VA_RESERVED_PDES: u64 = 0x0010_0000_0000;
/// Size of the GSP server-reserved PDE window (512 MiB).
pub const GPU_VA_RESERVED_SIZE: u64 = 512 << 20;
/// Default lower bound of allocatable client GPU virtual addresses (`64 GiB + 512 MiB`).
pub const GPU_VA_DEFAULT_BASE: u64 = GPU_VA_RESERVED_PDES + GPU_VA_RESERVED_SIZE;
/// Default upper bound of allocatable client GPU virtual addresses (`512 GiB`, keeping
/// `addr >> 8` inside 32 bits for `QMDV02_03`, `SEND_PCAS_A`, `GP_ENTRY`, and `RELEASE0_ADDRESS`).
pub const GPU_VA_DEFAULT_LIMIT: u64 = 0x0080_0000_0000;
/// Default guard gap inserted between auto-allocated GPU VA mappings (64 KiB).
pub const GPU_VA_DEFAULT_GUARD_GAP: u64 = 64 * 1024;
/// Minimum legal guard gap (one 4 KiB page).
pub const GPU_VA_MIN_GUARD_GAP: u64 = 4 * 1024;
/// Maximum concurrent client virtual address spaces tracked by a single manager.
pub const GPU_MAX_CLIENT_VASES: usize = 64;
/// Maximum active VA mappings allowed in a single client VAS.
pub const GPU_MAX_MAPPINGS_PER_VAS: usize = 4096;

/// `NV_VFN_PRIV_MMU_INVALIDATE` command word targeting one PDB (`TRIGGER | ACK_GLOBALLY | SYS_MEMBAR | ALL_VA`).
pub const TURING_MMU_INVALIDATE_PDB_CMD: u32 = 0x8000_00C1;
/// `NV_VFN_PRIV_MMU_INVALIDATE` command word invalidating all PDBs (`TRIGGER | ACK_GLOBALLY | SYS_MEMBAR | ALL_PDB | ALL_VA`).
pub const TURING_MMU_INVALIDATE_ALL_PDB_CMD: u32 = 0x8000_00C3;

const PAGE_4K: u64 = 4 * 1024;
const PAGE_64K: u64 = 64 * 1024;
const PAGE_2M: u64 = 2 * 1024 * 1024;
const PTE_ADDR_FIELD_MASK: u64 = 0x000F_FFFF_FFFF_FF00;

/// Unique non-zero identifier for a GPU client (process, container, or isolated driver).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuClientId(pub u64);

impl GpuClientId {
    /// Creates a validated non-zero client identifier.
    pub fn new(id: u64) -> Result<Self, GpuVasError> {
        if id == 0 {
            return Err(GpuVasError::InvalidClientId);
        }
        Ok(Self(id))
    }

    /// Returns the raw numeric client identifier.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Unique monotonic identifier for a GPU Virtual Address Space (never reused after destruction).
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct GpuVasId(pub u64);

impl GpuVasId {
    /// Returns the raw numeric VAS identifier.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Monotonic fence token returned by [`GpuVasManager::begin_unmap`] or
/// [`GpuVasManager::begin_destroy_vas`] and consumed by [`GpuVasManager::confirm_tlb_invalidate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct TlbInvalidateTicket(pub u64);

impl TlbInvalidateTicket {
    /// Returns the raw numeric ticket identifier.
    pub const fn raw(self) -> u64 {
        self.0
    }
}

/// Hardware page granularity supported by Turing `MMU VER2`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GpuPageSize {
    /// 4 KiB small page (Level 4 small page table).
    Page4K,
    /// 64 KiB big page (Level 4 big page table).
    Page64K,
    /// 2 MiB huge page (Level 3 dual-PDE leaf entry).
    Page2M,
}

impl GpuPageSize {
    /// Returns the page size in bytes.
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Page4K => PAGE_4K,
            Self::Page64K => PAGE_64K,
            Self::Page2M => PAGE_2M,
        }
    }

    /// Returns the alignment mask (`bytes() - 1`).
    pub const fn mask(self) -> u64 {
        self.bytes() - 1
    }

    /// Returns `true` if `addr` is aligned to this page size.
    pub const fn is_aligned(self, addr: u64) -> bool {
        (addr & self.mask()) == 0
    }
}

/// Physical backing memory aperture encoded in Turing `MMU VER2` PDE/PTE entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub enum GpuMemAperture {
    /// Dedicated GPU local video memory (`VID_MEM`).
    Vram,
    /// Cache-coherent host system memory (`SYS_MEM_COHERENT`).
    SysmemCoherent,
    /// Non-coherent host system memory (`SYS_MEM_NONCOHERENT`).
    SysmemNonCoherent,
}

impl GpuMemAperture {
    /// Encodes the 2-bit aperture field used in `NV_MMU_VER2_PDE` entries (`1=VID, 2=SYS_COH, 3=SYS_NCOH`).
    pub const fn pde_bits(self) -> u64 {
        match self {
            Self::Vram => 1,
            Self::SysmemCoherent => 2,
            Self::SysmemNonCoherent => 3,
        }
    }

    /// Decodes the 2-bit aperture field from a `NV_MMU_VER2_PDE` entry (`0` means invalid/empty).
    pub const fn from_pde_bits(bits: u64) -> Option<Self> {
        match bits & 0x3 {
            1 => Some(Self::Vram),
            2 => Some(Self::SysmemCoherent),
            3 => Some(Self::SysmemNonCoherent),
            _ => None,
        }
    }

    /// Encodes the 2-bit aperture field used in `NV_MMU_VER2_PTE` entries (`0=VID, 2=SYS_COH, 3=SYS_NCOH`).
    pub const fn pte_bits(self) -> u64 {
        match self {
            Self::Vram => 0,
            Self::SysmemCoherent => 2,
            Self::SysmemNonCoherent => 3,
        }
    }

    /// Decodes the 2-bit aperture field from a `NV_MMU_VER2_PTE` entry (`1` is reserved/invalid).
    pub const fn from_pte_bits(bits: u64) -> Result<Self, GpuVasError> {
        match bits & 0x3 {
            0 => Ok(Self::Vram),
            2 => Ok(Self::SysmemCoherent),
            3 => Ok(Self::SysmemNonCoherent),
            _ => Err(GpuVasError::InvalidPageTableEntry(
                "reserved PTE aperture value 1",
            )),
        }
    }
}

/// Permissions and Turing memory-kind attributes for a GPU VA mapping.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuMapFlags {
    /// Whether GPU engines may read from this mapping.
    pub readable: bool,
    /// Whether GPU engines may write to this mapping.
    pub writable: bool,
    /// 8-bit Turing MMU page kind (`0x00` pitch linear, `0x06` generic 16Bx2 block-linear, etc.).
    pub kind: u8,
    /// Sets the `VOL` bit to bypass GPU L2 caching (always forced on for sysmem PTEs).
    pub uncached: bool,
    /// Sets the hardware `PRIV` bit (disallows unprivileged execution/access).
    pub privileged: bool,
}

impl GpuMapFlags {
    /// Constructs standard user-accessible read-only flags with the given memory kind.
    pub const fn read_only(kind: u8) -> Self {
        Self {
            readable: true,
            writable: false,
            kind,
            uncached: false,
            privileged: false,
        }
    }

    /// Constructs standard user-accessible read-write flags with the given memory kind.
    pub const fn read_write(kind: u8) -> Self {
        Self {
            readable: true,
            writable: true,
            kind,
            uncached: false,
            privileged: false,
        }
    }

    /// Constructs user-accessible uncached read-write flags (e.g., command rings/semaphores).
    pub const fn read_write_uncached(kind: u8) -> Self {
        Self {
            readable: true,
            writable: true,
            kind,
            uncached: true,
            privileged: false,
        }
    }

    /// Validates that flags are representable in Turing `MMU VER2` hardware PTEs.
    pub fn validate(self) -> Result<(), GpuVasError> {
        // Turing PTEs carry a single `RO` bit and no write-only mode; require `readable` on all
        // mapped entries so software policy matches hardware enforcement 1:1.
        if !self.readable {
            return Err(GpuVasError::InvalidFlags);
        }
        Ok(())
    }
}

/// Type of GPU access validated against a client's VAS before submission.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum GpuAccessKind {
    /// Shader / compute / texture read.
    Read,
    /// Shader / compute / render-target write.
    Write,
    /// Pushbuffer command fetch or shader instruction fetch (must be non-privileged).
    Execute,
    /// Copy-engine DMA read from GPU VA.
    DmaRead,
    /// Copy-engine DMA write to GPU VA.
    DmaWrite,
}

impl GpuAccessKind {
    /// Returns `true` if this access mutates memory.
    pub const fn is_write(self) -> bool {
        matches!(self, Self::Write | Self::DmaWrite)
    }
}

/// Contiguous physical VRAM or sysmem backing range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuPhysSpan {
    /// Backing memory aperture.
    pub aperture: GpuMemAperture,
    /// Physical base address (4 KiB aligned).
    pub phys_base: u64,
    /// Span size in bytes (non-zero, 4 KiB multiple).
    pub size: u64,
}

impl GpuPhysSpan {
    /// Validates and constructs a physical backing span.
    pub fn new(aperture: GpuMemAperture, phys_base: u64, size: u64) -> Result<Self, GpuVasError> {
        if size == 0 || (size & (PAGE_4K - 1)) != 0 {
            return Err(GpuVasError::MisalignedSize {
                size,
                align: PAGE_4K,
            });
        }
        if (phys_base & (PAGE_4K - 1)) != 0 {
            return Err(GpuVasError::MisalignedAddress {
                addr: phys_base,
                align: PAGE_4K,
            });
        }
        let end = phys_base
            .checked_add(size)
            .ok_or(GpuVasError::AddressOverflow)?;
        if end > TURING_PA_LIMIT {
            return Err(GpuVasError::AddressOverflow);
        }
        Ok(Self {
            aperture,
            phys_base,
            size,
        })
    }

    /// Exclusive physical end address.
    pub const fn phys_end(self) -> u64 {
        self.phys_base + self.size
    }

    /// Returns `true` if `self` and `other` occupy the same aperture and share at least one byte.
    pub const fn overlaps(self, other: Self) -> bool {
        self.aperture as u8 == other.aperture as u8
            && self.phys_base < other.phys_end()
            && other.phys_base < self.phys_end()
    }
}

/// Contiguous GPU virtual address range.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuVaRange {
    /// Starting GPU virtual address.
    pub gpu_va: u64,
    /// Size in bytes.
    pub size: u64,
}

impl GpuVaRange {
    /// Exclusive virtual end address.
    pub const fn gpu_va_end(self) -> u64 {
        self.gpu_va + self.size
    }
}

/// Capability-scoped mapping handle returned by [`GpuVasManager::map_auto`] or
/// [`GpuVasManager::map_fixed`] binding a GPU VA range to its owning VAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct GpuVasHandle {
    /// Owning virtual address space.
    pub vas_id: GpuVasId,
    /// Mapped GPU virtual address.
    pub gpu_va: u64,
    /// Mapped length in bytes.
    pub size: u64,
}

/// Request describing a new mapping into a client GPU VAS.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuMapRequest {
    /// Target client virtual address space.
    pub vas_id: GpuVasId,
    /// Physical VRAM or sysmem backing span.
    pub phys: GpuPhysSpan,
    /// Hardware page granularity (`4 KiB`, `64 KiB`, or `2 MiB`).
    pub page_size: GpuPageSize,
    /// Read/write/kind/cache/privilege attributes.
    pub flags: GpuMapFlags,
    /// Must be `true` (and `!flags.writable`) to explicitly permit read-only sharing of the same
    /// physical backing pages across multiple VASes (e.g., immutable model weights or shader packs).
    pub allow_shared_ro: bool,
}

/// 5-level Turing `MMU VER2` page-table indices decomposed from a 49-bit virtual address.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TuringVaIndices {
    /// Level 0 root directory index (`va[48:47]`, 0..4).
    pub pd3: u16,
    /// Level 1 directory index (`va[46:38]`, 0..512).
    pub pd2: u16,
    /// Level 2 directory index (`va[37:29]`, 0..512).
    pub pd1: u16,
    /// Level 3 dual-PDE directory index (`va[28:21]`, 0..256; each slot covers 2 MiB).
    pub pd0: u16,
    /// Level 4 small (4 KiB) page-table index (`va[20:12]`, 0..512).
    pub pt_4k: u16,
    /// Level 4 big (64 KiB) page-table index (`va[20:16]`, 0..32).
    pub pt_64k: u16,
}

impl TuringVaIndices {
    /// Decomposes a 49-bit Turing GPU virtual address into its 5-level table indices.
    pub fn from_va(va: u64) -> Result<Self, GpuVasError> {
        if va >= TURING_VA_LIMIT {
            return Err(GpuVasError::AddressOverflow);
        }
        Ok(Self {
            pd3: ((va >> 47) & 0x3) as u16,
            pd2: ((va >> 38) & 0x1FF) as u16,
            pd1: ((va >> 29) & 0x1FF) as u16,
            pd0: ((va >> 21) & 0xFF) as u16,
            pt_4k: ((va >> 12) & 0x1FF) as u16,
            pt_64k: ((va >> 16) & 0x1F) as u16,
        })
    }
}

/// Turing `NV_MMU_VER2_PDE` directory entry (Levels 0, 1, 2, or one half of a Level 3 dual PDE).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TuringPde {
    /// Aperture holding the next-level page directory or page table.
    pub aperture: GpuMemAperture,
    /// 4 KiB-aligned physical address of the child table.
    pub phys_addr: u64,
    /// `VOL` bit (`1` for volatile/uncached table walks).
    pub volatile: bool,
}

impl TuringPde {
    /// Encodes a Turing `NV_MMU_VER2_PDE` 64-bit word (`(pa >> 4) | (aper << 1) | (vol << 3)`).
    pub fn encode(self) -> Result<u64, GpuVasError> {
        if (self.phys_addr & (PAGE_4K - 1)) != 0 {
            return Err(GpuVasError::MisalignedAddress {
                addr: self.phys_addr,
                align: PAGE_4K,
            });
        }
        if self.phys_addr >= TURING_PA_LIMIT {
            return Err(GpuVasError::AddressOverflow);
        }
        let vol = if self.volatile { 1u64 << 3 } else { 0 };
        Ok(((self.phys_addr & !(PAGE_4K - 1)) >> 4) | (self.aperture.pde_bits() << 1) | vol)
    }

    /// Decodes a raw 64-bit `NV_MMU_VER2_PDE` word (`Ok(None)` when aperture is `0`/invalid).
    pub fn decode(raw: u64) -> Result<Option<Self>, GpuVasError> {
        if (raw & 1) != 0 {
            return Err(GpuVasError::InvalidPageTableEntry(
                "PDE has leaf PTE bit 0 set",
            ));
        }
        if (raw & 0xFFF0_0000_0000_00F0) != 0 {
            return Err(GpuVasError::InvalidPageTableEntry(
                "PDE has non-zero reserved bits",
            ));
        }
        let Some(aperture) = GpuMemAperture::from_pde_bits(raw >> 1) else {
            return Ok(None);
        };
        let phys_addr = (raw & PTE_ADDR_FIELD_MASK) << 4;
        let volatile = ((raw >> 3) & 1) != 0;
        Ok(Some(Self {
            aperture,
            phys_addr,
            volatile,
        }))
    }
}

/// Turing `NV_MMU_VER2_PTE` 64-bit page-table entry (matches `nvgpu_exec::GpuMmu::make_pte_kind`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TuringPte {
    /// Physical frame address (4 KiB aligned; 64 KiB / 2 MiB aligned for larger pages).
    pub phys_addr: u64,
    /// Backing memory aperture (`0=VID_MEM`, `2=SYS_COH`, `3=SYS_NCOH`).
    pub aperture: GpuMemAperture,
    /// `VOL` bit (`1` for sysmem or uncached VRAM).
    pub volatile: bool,
    /// `PRIV` bit (bit 5).
    pub privileged: bool,
    /// `RO` bit (bit 6).
    pub read_only: bool,
    /// `ATOMIC_DISABLE` bit (bit 7).
    pub atomic_disable: bool,
    /// 8-bit Turing memory kind (bits `[63:56]`).
    pub kind: u8,
}

impl TuringPte {
    /// Encodes a valid Turing `NV_MMU_VER2_PTE` 64-bit word.
    pub fn encode(self) -> Result<u64, GpuVasError> {
        if (self.phys_addr & (PAGE_4K - 1)) != 0 {
            return Err(GpuVasError::MisalignedAddress {
                addr: self.phys_addr,
                align: PAGE_4K,
            });
        }
        if self.phys_addr >= TURING_PA_LIMIT {
            return Err(GpuVasError::AddressOverflow);
        }
        let aper = self.aperture.pte_bits();
        let vol = if self.volatile || self.aperture != GpuMemAperture::Vram {
            1u64 << 3
        } else {
            0
        };
        let prv = if self.privileged { 1u64 << 5 } else { 0 };
        let ro = if self.read_only { 1u64 << 6 } else { 0 };
        let atom = if self.atomic_disable { 1u64 << 7 } else { 0 };
        Ok(1u64
            | (aper << 1)
            | vol
            | prv
            | ro
            | atom
            | ((self.phys_addr & !(PAGE_4K - 1)) >> 4)
            | ((self.kind as u64) << 56))
    }

    /// Decodes a raw 64-bit `NV_MMU_VER2_PTE` word (`Ok(None)` when valid bit 0 is clear).
    pub fn decode(raw: u64) -> Result<Option<Self>, GpuVasError> {
        if (raw & 1) == 0 {
            return Ok(None);
        }
        if (raw & 0x00F0_0000_0000_0010) != 0 {
            return Err(GpuVasError::InvalidPageTableEntry(
                "PTE has non-zero reserved bits",
            ));
        }
        let aperture = GpuMemAperture::from_pte_bits(raw >> 1)?;
        let phys_addr = (raw & PTE_ADDR_FIELD_MASK) << 4;
        Ok(Some(Self {
            phys_addr,
            aperture,
            volatile: ((raw >> 3) & 1) != 0,
            privileged: ((raw >> 5) & 1) != 0,
            read_only: ((raw >> 6) & 1) != 0,
            atomic_disable: ((raw >> 7) & 1) != 0,
            kind: (raw >> 56) as u8,
        }))
    }
}

/// Decoded 128-bit Turing Level-3 `DUAL_PDE` entry covering a 2 MiB VA window.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum TuringDualPde {
    /// Neither 2 MiB leaf nor 64 KiB/4 KiB child page tables are populated.
    Empty,
    /// Direct 2 MiB huge-page leaf PTE stored in the lower 64 bits (`hi == 0`).
    Huge2M(TuringPte),
    /// Child page-table pointers (big 64 KiB table in `lo`, small 4 KiB table in `hi`).
    SubTables {
        /// Optional 64 KiB big page-table directory pointer (lower 64 bits).
        big_64k_pt: Option<TuringPde>,
        /// Optional 4 KiB small page-table directory pointer (upper 64 bits).
        small_4k_pt: Option<TuringPde>,
    },
}

impl TuringDualPde {
    /// Encodes a Level-3 `DUAL_PDE` into its `(lo, hi)` 64-bit VRAM words.
    pub fn encode(self) -> Result<(u64, u64), GpuVasError> {
        match self {
            Self::Empty => Ok((0, 0)),
            Self::Huge2M(pte) => {
                if !GpuPageSize::Page2M.is_aligned(pte.phys_addr) {
                    return Err(GpuVasError::MisalignedAddress {
                        addr: pte.phys_addr,
                        align: PAGE_2M,
                    });
                }
                Ok((pte.encode()?, 0))
            }
            Self::SubTables {
                big_64k_pt,
                small_4k_pt,
            } => {
                let lo = match big_64k_pt {
                    Some(p) => p.encode()?,
                    None => 0,
                };
                let hi = match small_4k_pt {
                    Some(p) => p.encode()?,
                    None => 0,
                };
                Ok((lo, hi))
            }
        }
    }

    /// Decodes raw `(lo, hi)` words from a Level-3 `DUAL_PDE`, rejecting illegal hybrid entries.
    pub fn decode(lo: u64, hi: u64) -> Result<Self, GpuVasError> {
        if (lo & 1) != 0 {
            if hi != 0 {
                return Err(GpuVasError::InvalidPageTableEntry(
                    "DUAL_PDE cannot combine 2 MiB leaf PTE with small page table",
                ));
            }
            let pte = TuringPte::decode(lo)?
                .ok_or(GpuVasError::InvalidPageTableEntry("invalid 2 MiB leaf PTE"))?;
            if !GpuPageSize::Page2M.is_aligned(pte.phys_addr) {
                return Err(GpuVasError::MisalignedAddress {
                    addr: pte.phys_addr,
                    align: PAGE_2M,
                });
            }
            return Ok(Self::Huge2M(pte));
        }
        let big = TuringPde::decode(lo)?;
        let small = TuringPde::decode(hi)?;
        if big.is_none() && small.is_none() {
            Ok(Self::Empty)
        } else {
            Ok(Self::SubTables {
                big_64k_pt: big,
                small_4k_pt: small,
            })
        }
    }
}

/// Encodes the Turing channel instance-block PDB header `(pdb_lo, pdb_hi)` with `VER2 | 64K`.
pub fn encode_instance_block_pdb(pdb_phys: u64) -> Result<(u32, u32), GpuVasError> {
    if pdb_phys == 0 || (pdb_phys & (PAGE_4K - 1)) != 0 {
        return Err(GpuVasError::InvalidPdb(pdb_phys));
    }
    if pdb_phys >= TURING_PA_LIMIT {
        return Err(GpuVasError::AddressOverflow);
    }
    let pdb_lo = ((pdb_phys as u32) & !0xFFF) | (1 << 10) | (1 << 11);
    let pdb_hi = (pdb_phys >> 32) as u32;
    Ok((pdb_lo, pdb_hi))
}

/// Encodes the `NV_VFN_PRIV_MMU_INVALIDATE_PDB_{LO,HI}` words and targeted command word for a
/// single client PDB (`VID_MEM` aperture).
pub fn encode_tlb_invalidate_pdb(pdb_phys: u64) -> Result<(u32, u32, u32), GpuVasError> {
    if pdb_phys == 0 || (pdb_phys & (PAGE_4K - 1)) != 0 {
        return Err(GpuVasError::InvalidPdb(pdb_phys));
    }
    if pdb_phys >= TURING_PA_LIMIT {
        return Err(GpuVasError::AddressOverflow);
    }
    let pdb_lo = (pdb_phys >> 8) as u32;
    let pdb_hi = (pdb_phys >> 40) as u32;
    Ok((pdb_lo, pdb_hi, TURING_MMU_INVALIDATE_PDB_CMD))
}

/// Configuration parameters for [`GpuVasManager`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuVasConfig {
    /// Inclusive lower bound of client GPU virtual address allocations.
    pub va_base: u64,
    /// Exclusive upper bound of client GPU virtual address allocations (`<= TURING_VA_LIMIT`).
    pub va_limit: u64,
    /// Guard gap in bytes placed around auto-allocated VA ranges (`>= 4 KiB`, 4 KiB multiple).
    pub guard_gap: u64,
    /// Maximum concurrent active client VASes.
    pub max_vases: usize,
    /// Maximum active mappings per client VAS.
    pub max_mappings_per_vas: usize,
}

impl Default for GpuVasConfig {
    fn default() -> Self {
        Self {
            va_base: GPU_VA_DEFAULT_BASE,
            va_limit: GPU_VA_DEFAULT_LIMIT,
            guard_gap: GPU_VA_DEFAULT_GUARD_GAP,
            max_vases: GPU_MAX_CLIENT_VASES,
            max_mappings_per_vas: GPU_MAX_MAPPINGS_PER_VAS,
        }
    }
}

/// Fail-closed error returned by GPU VAS allocation, mapping, validation, or teardown.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum GpuVasError {
    /// Client ID `0` is reserved/invalid.
    InvalidClientId,
    /// Configuration parameters are invalid (bounds, alignment, or zero limits).
    InvalidConfig(&'static str),
    /// Root PDB physical address is zero or not 4 KiB aligned.
    InvalidPdb(u64),
    /// Root PDB physical address is already bound to an active or quarantined VAS.
    DuplicatePdb(u64),
    /// Optional PDB page pool is not configured or has no free 4 KiB pages remaining.
    PdbPoolExhausted,
    /// Maximum concurrent client VAS limit reached.
    MaxVasesReached { limit: usize },
    /// Referenced VAS does not exist or has already been destroyed.
    UnknownVas(GpuVasId),
    /// Maximum mapping count for this VAS reached.
    MaxMappingsReached { vas_id: GpuVasId, limit: usize },
    /// Requested flags cannot be represented safely in hardware PTEs.
    InvalidFlags,
    /// Address is not aligned to the required page granularity.
    MisalignedAddress { addr: u64, align: u64 },
    /// Size is zero or not a multiple of the required page granularity.
    MisalignedSize { size: u64, align: u64 },
    /// Address calculation wrapped or exceeded hardware 49-bit VA / 52-bit PA limits.
    AddressOverflow,
    /// Requested VA lies outside the client VAS window or overlaps the GSP reserved PDE window.
    VaOutOfWindow { gpu_va: u64, size: u64 },
    /// Requested fixed VA overlaps an active or quarantined VA range in this VAS.
    VaOverlap { gpu_va: u64 },
    /// No free aligned VA range with guard gaps remains in this VAS.
    VaSpaceExhausted { vas_id: GpuVasId },
    /// Physical backing range conflicts with an existing incompatible lease in another or same VAS.
    PhysicalAliasConflict { existing_vas: GpuVasId },
    /// Physical backing range is quarantined pending hardware TLB invalidation confirmation.
    PhysicalRangeQuarantined { ticket: TlbInvalidateTicket },
    /// Zero-length GPU access submission is invalid.
    ZeroLengthAccess,
    /// GPU virtual address is not mapped in the submitting client's VAS.
    UnmappedAddress { vas_id: GpuVasId, gpu_va: u64 },
    /// GPU access crosses beyond the end of the containing mapping (or into a guard gap).
    OutOfBounds {
        gpu_va: u64,
        len: u64,
        mapping_end: u64,
    },
    /// Write or DMA-write targeted a read-only GPU VA mapping.
    WriteToReadOnly { vas_id: GpuVasId, gpu_va: u64 },
    /// Execute submission targeted a privileged mapping.
    PrivilegedAccessDenied { vas_id: GpuVasId, gpu_va: u64 },
    /// Client submitted a mapping handle owned by a different VAS.
    ForeignVasHandle {
        expected: GpuVasId,
        actual: GpuVasId,
    },
    /// Empty command submission batch rejected fail-closed.
    EmptySubmission,
    /// Unknown or already-confirmed TLB invalidation ticket.
    UnknownTlbTicket(TlbInvalidateTicket),
    /// Malformed hardware Turing PDE/PTE bitfield.
    InvalidPageTableEntry(&'static str),
}

impl fmt::Display for GpuVasError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{self:?}")
    }
}

/// Active GPU VA mapping entry stored inside a [`ClientVas`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GpuVaMapping {
    /// Mapped GPU virtual address.
    pub gpu_va: u64,
    /// Physical backing span.
    pub phys: GpuPhysSpan,
    /// Hardware page size used for this mapping.
    pub page_size: GpuPageSize,
    /// Permission and kind flags.
    pub flags: GpuMapFlags,
    /// Whether explicit cross-client read-only sharing was requested.
    pub allow_shared_ro: bool,
}

impl GpuVaMapping {
    /// Exclusive virtual end address.
    pub const fn gpu_va_end(self) -> u64 {
        self.gpu_va + self.phys.size
    }

    /// Builds the hardware [`TuringPte`] for the page covering `page_offset` bytes into this mapping.
    pub fn pte_at_offset(self, page_offset: u64) -> Result<TuringPte, GpuVasError> {
        let aligned_off = page_offset & !self.page_size.mask();
        if aligned_off >= self.phys.size {
            return Err(GpuVasError::OutOfBounds {
                gpu_va: self.gpu_va.saturating_add(page_offset),
                len: 1,
                mapping_end: self.gpu_va_end(),
            });
        }
        Ok(TuringPte {
            phys_addr: self.phys.phys_base + aligned_off,
            aperture: self.phys.aperture,
            volatile: self.flags.uncached || self.phys.aperture != GpuMemAperture::Vram,
            privileged: self.flags.privileged,
            read_only: !self.flags.writable,
            atomic_disable: false,
            kind: self.flags.kind,
        })
    }
}

/// Verified translation returned by [`GpuVasManager::validate_va_access`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ValidatedGpuAccess {
    /// Submitting client's VAS identifier.
    pub vas_id: GpuVasId,
    /// Root PDB physical address for the submitting VAS.
    pub pdb_phys: u64,
    /// Validated GPU virtual address.
    pub gpu_va: u64,
    /// Translated starting physical address.
    pub phys_addr: u64,
    /// Validated byte length.
    pub len: u64,
    /// Backing physical aperture.
    pub aperture: GpuMemAperture,
    /// Hardware page granularity of the containing mapping.
    pub page_size: GpuPageSize,
    /// Exact encoded Turing `NV_MMU_VER2_PTE` for the starting page.
    pub pte_raw: u64,
}

/// Reclamation accounting returned by [`GpuVasManager::confirm_tlb_invalidate`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlbFlushReclaim {
    /// Confirmed ticket.
    pub ticket: TlbInvalidateTicket,
    /// Root PDB that was invalidated.
    pub pdb_phys: u64,
    /// Number of quarantined physical leases reclaimed.
    pub reclaimed_entries: usize,
    /// Total quarantined physical bytes released for reuse.
    pub reclaimed_phys_bytes: u64,
    /// Total quarantined VA bytes released for reuse.
    pub reclaimed_va_bytes: u64,
    /// `true` if a destroyed VAS root PDB page was also returned to the pool.
    pub reclaimed_pdb: bool,
}

/// Reclamation accounting returned by atomic [`GpuVasManager::destroy_vas`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VasTeardownReport {
    /// Destroyed VAS identifier.
    pub vas_id: GpuVasId,
    /// Owning client identifier.
    pub client_id: GpuClientId,
    /// Root PDB physical address released by teardown.
    pub pdb_phys: u64,
    /// Active mappings torn down.
    pub reclaimed_mappings: usize,
    /// Active + quarantined VA bytes reclaimed.
    pub reclaimed_va_bytes: u64,
    /// Active + quarantined physical bytes reclaimed.
    pub reclaimed_phys_bytes: u64,
    /// Pending unmap TLB tickets subsumed by full-VAS teardown.
    pub reclaimed_pending_tickets: usize,
}

/// Per-VAS read-only diagnostic summary.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClientVasSummary {
    /// Unique VAS identifier.
    pub vas_id: GpuVasId,
    /// Owning client identifier.
    pub client_id: GpuClientId,
    /// Human-readable label (e.g., `"native-compute"` or app/service name).
    pub label: String,
    /// Distinct 4 KiB-aligned root PDB physical address.
    pub pdb_phys: u64,
    /// Number of active mappings in this VAS.
    pub active_mappings: usize,
    /// Total mapped virtual bytes.
    pub mapped_va_bytes: u64,
    /// Total mapped physical bytes.
    pub mapped_phys_bytes: u64,
    /// Quarantined VA ranges awaiting TLB invalidation.
    pub quarantined_va_ranges: usize,
    /// Validations accepted for this VAS.
    pub validations_ok: u64,
    /// Validations rejected for this VAS.
    pub validations_denied: u64,
}

/// Global read-only diagnostic snapshot of [`GpuVasManager`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct GpuVasSummary {
    /// Number of currently live isolated client VASes.
    pub active_vases: usize,
    /// Configured upper bound on live client VASes.
    pub max_vases: usize,
    /// Allocatable VA window lower bound.
    pub va_base: u64,
    /// Allocatable VA window upper bound.
    pub va_limit: u64,
    /// Auto-allocation guard gap in bytes.
    pub guard_gap: u64,
    /// Total active VA mappings across all live VASes.
    pub total_active_mappings: usize,
    /// Total active physical lease records across all live VASes.
    pub total_active_phys_leases: usize,
    /// Total quarantined physical lease records awaiting TLB invalidation.
    pub total_quarantined_phys_leases: usize,
    /// Total active mapped VA bytes across all live VASes.
    pub total_mapped_va_bytes: u64,
    /// Total active mapped physical bytes across all live VASes.
    pub total_mapped_phys_bytes: u64,
    /// Total quarantined physical bytes awaiting TLB invalidation.
    pub quarantined_phys_bytes: u64,
    /// Outstanding TLB invalidation tickets.
    pub pending_tlb_tickets: usize,
    /// Cumulative VASes created.
    pub total_vases_created: u64,
    /// Cumulative VASes destroyed.
    pub total_vases_destroyed: u64,
    /// Cumulative validated GPU VA accesses.
    pub total_validations_ok: u64,
    /// Cumulative rejected GPU VA accesses.
    pub total_validations_denied: u64,
    /// Cumulative cross-client/writable physical aliasing rejections.
    pub total_alias_conflicts: u64,
    /// Cumulative quarantine reuse rejections.
    pub total_quarantine_rejections: u64,
    /// Per-VAS summaries in deterministic `GpuVasId` order.
    pub clients: Vec<ClientVasSummary>,
}

const NONE_U32: u32 = u32::MAX;

#[inline]
const fn mix64(mut x: u64) -> u64 {
    x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
    x = (x ^ (x >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    x ^ (x >> 31)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LeaseState {
    Mapped,
    PendingTlbInvalidate { ticket: TlbInvalidateTicket },
}

#[derive(Clone, Copy, Debug)]
struct AvlLinks {
    left: u32,
    right: u32,
    parent: u32,
    height: u8,
}

impl AvlLinks {
    const EMPTY: Self = Self {
        left: NONE_U32,
        right: NONE_U32,
        parent: NONE_U32,
        height: 1,
    };
}

trait AvlNode: Sized {
    fn links(&self) -> &AvlLinks;
    fn links_mut(&mut self) -> &mut AvlLinks;
    fn recompute_aug(nodes: &mut [Self], idx: u32);
}

#[inline]
fn avl_height<T: AvlNode>(nodes: &[T], idx: u32) -> i32 {
    if idx == NONE_U32 {
        0
    } else {
        nodes[idx as usize].links().height as i32
    }
}

#[inline]
fn avl_recompute<T: AvlNode>(nodes: &mut [T], idx: u32) {
    let left = nodes[idx as usize].links().left;
    let right = nodes[idx as usize].links().right;
    let lh = avl_height(nodes, left);
    let rh = avl_height(nodes, right);
    nodes[idx as usize].links_mut().height = (1 + lh.max(rh)) as u8;
    T::recompute_aug(nodes, idx);
}

#[inline]
fn avl_replace_child<T: AvlNode>(
    nodes: &mut [T],
    root: &mut u32,
    parent: u32,
    old_child: u32,
    new_child: u32,
) {
    if parent == NONE_U32 {
        *root = new_child;
    } else if nodes[parent as usize].links().left == old_child {
        nodes[parent as usize].links_mut().left = new_child;
    } else {
        nodes[parent as usize].links_mut().right = new_child;
    }
}

fn avl_rotate_left<T: AvlNode>(nodes: &mut [T], root: &mut u32, x: u32) -> u32 {
    let y = nodes[x as usize].links().right;
    let t2 = nodes[y as usize].links().left;
    let parent = nodes[x as usize].links().parent;

    nodes[y as usize].links_mut().left = x;
    nodes[x as usize].links_mut().parent = y;
    nodes[x as usize].links_mut().right = t2;
    if t2 != NONE_U32 {
        nodes[t2 as usize].links_mut().parent = x;
    }
    nodes[y as usize].links_mut().parent = parent;
    avl_replace_child(nodes, root, parent, x, y);

    avl_recompute(nodes, x);
    avl_recompute(nodes, y);
    y
}

fn avl_rotate_right<T: AvlNode>(nodes: &mut [T], root: &mut u32, x: u32) -> u32 {
    let y = nodes[x as usize].links().left;
    let t2 = nodes[y as usize].links().right;
    let parent = nodes[x as usize].links().parent;

    nodes[y as usize].links_mut().right = x;
    nodes[x as usize].links_mut().parent = y;
    nodes[x as usize].links_mut().left = t2;
    if t2 != NONE_U32 {
        nodes[t2 as usize].links_mut().parent = x;
    }
    nodes[y as usize].links_mut().parent = parent;
    avl_replace_child(nodes, root, parent, x, y);

    avl_recompute(nodes, x);
    avl_recompute(nodes, y);
    y
}

fn avl_rebalance<T: AvlNode>(nodes: &mut [T], root: &mut u32, mut cur: u32) {
    while cur != NONE_U32 {
        avl_recompute(nodes, cur);
        let left = nodes[cur as usize].links().left;
        let right = nodes[cur as usize].links().right;
        let bf = avl_height(nodes, left) - avl_height(nodes, right);
        if bf > 1 {
            let ll = nodes[left as usize].links().left;
            let lr = nodes[left as usize].links().right;
            if avl_height(nodes, ll) < avl_height(nodes, lr) {
                avl_rotate_left(nodes, root, left);
            }
            cur = avl_rotate_right(nodes, root, cur);
        } else if bf < -1 {
            let rl = nodes[right as usize].links().left;
            let rr = nodes[right as usize].links().right;
            if avl_height(nodes, rl) > avl_height(nodes, rr) {
                avl_rotate_right(nodes, root, right);
            }
            cur = avl_rotate_left(nodes, root, cur);
        }
        cur = nodes[cur as usize].links().parent;
    }
}

fn avl_detach<T: AvlNode>(nodes: &mut [T], root: &mut u32, target: u32) {
    let left = nodes[target as usize].links().left;
    let right = nodes[target as usize].links().right;
    let parent = nodes[target as usize].links().parent;

    let rebalance_start = if left == NONE_U32 || right == NONE_U32 {
        let child = if left != NONE_U32 { left } else { right };
        avl_replace_child(nodes, root, parent, target, child);
        if child != NONE_U32 {
            nodes[child as usize].links_mut().parent = parent;
        }
        parent
    } else {
        let mut succ = right;
        while nodes[succ as usize].links().left != NONE_U32 {
            succ = nodes[succ as usize].links().left;
        }
        let succ_right = nodes[succ as usize].links().right;
        let succ_parent = nodes[succ as usize].links().parent;
        if succ_parent == target {
            nodes[succ as usize].links_mut().left = left;
            nodes[left as usize].links_mut().parent = succ;
            nodes[succ as usize].links_mut().parent = parent;
            avl_replace_child(nodes, root, parent, target, succ);
            succ
        } else {
            avl_replace_child(nodes, root, succ_parent, succ, succ_right);
            if succ_right != NONE_U32 {
                nodes[succ_right as usize].links_mut().parent = succ_parent;
            }
            nodes[succ as usize].links_mut().left = left;
            nodes[left as usize].links_mut().parent = succ;
            nodes[succ as usize].links_mut().right = right;
            nodes[right as usize].links_mut().parent = succ;
            nodes[succ as usize].links_mut().parent = parent;
            avl_replace_child(nodes, root, parent, target, succ);
            succ_parent
        }
    };

    *nodes[target as usize].links_mut() = AvlLinks::EMPTY;
    avl_rebalance(nodes, root, rebalance_start);
}

#[derive(Clone, Copy, Debug)]
struct MappingNode {
    active: bool,
    mapping: GpuVaMapping,
    lease_slot: u32,
    next_free: u32,
}

#[derive(Clone, Copy, Debug)]
struct LeaseSlot {
    avl: AvlLinks,
    max_end: u64,
    active: bool,
    span: GpuPhysSpan,
    owner_vas: GpuVasId,
    writable: bool,
    allow_shared_ro: bool,
    state: LeaseState,
    vas_prev: u32,
    vas_next: u32,
    ticket_prev: u32,
    ticket_next: u32,
}

impl AvlNode for LeaseSlot {
    #[inline]
    fn links(&self) -> &AvlLinks {
        &self.avl
    }
    #[inline]
    fn links_mut(&mut self) -> &mut AvlLinks {
        &mut self.avl
    }
    #[inline]
    fn recompute_aug(nodes: &mut [Self], idx: u32) {
        let mut me = nodes[idx as usize].span.phys_end();
        let left = nodes[idx as usize].avl.left;
        let right = nodes[idx as usize].avl.right;
        if left != NONE_U32 {
            me = me.max(nodes[left as usize].max_end);
        }
        if right != NONE_U32 {
            me = me.max(nodes[right as usize].max_end);
        }
        nodes[idx as usize].max_end = me;
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingTlbKind {
    Unmap { gpu_va: u64, va_bytes: u64 },
    DestroyVas { pdb_from_pool: bool, va_bytes: u64 },
}

#[derive(Clone, Copy, Debug)]
struct PendingTlbSlot {
    active: bool,
    ticket: TlbInvalidateTicket,
    vas_id: GpuVasId,
    pdb_phys: u64,
    kind: PendingTlbKind,
    lease_head: u32,
    vas_ticket_prev: u32,
    vas_ticket_next: u32,
}

#[derive(Clone, Debug)]
struct PdbPool {
    base: u64,
    limit: u64,
    cursor: u64,
    free_list: Vec<u64>,
}

impl PdbPool {
    fn new(base: u64, limit: u64) -> Result<Self, GpuVasError> {
        if base == 0
            || limit <= base
            || (base & (PAGE_4K - 1)) != 0
            || (limit & (PAGE_4K - 1)) != 0
            || limit > TURING_PA_LIMIT
        {
            return Err(GpuVasError::InvalidConfig("invalid PDB pool bounds"));
        }
        Ok(Self {
            base,
            limit,
            cursor: base,
            free_list: Vec::new(),
        })
    }

    fn alloc(&mut self) -> Result<u64, GpuVasError> {
        if let Some(pa) = self.free_list.pop() {
            return Ok(pa);
        }
        let next = self
            .cursor
            .checked_add(PAGE_4K)
            .ok_or(GpuVasError::PdbPoolExhausted)?;
        if next > self.limit {
            return Err(GpuVasError::PdbPoolExhausted);
        }
        let pa = self.cursor;
        self.cursor = next;
        Ok(pa)
    }

    fn free(&mut self, pa: u64) {
        if pa >= self.base
            && pa < self.limit
            && (pa & (PAGE_4K - 1)) == 0
            && !self.free_list.contains(&pa)
        {
            self.free_list.push(pa);
        }
    }

    fn available_pages(&self) -> u64 {
        ((self.limit - self.cursor) / PAGE_4K) + (self.free_list.len() as u64)
    }
}

struct ClientVas {
    id: GpuVasId,
    client_id: GpuClientId,
    label: String,
    pdb_phys: u64,
    pdb_from_pool: bool,
    sorted_vas: Vec<u64>,
    sorted_nodes: Vec<u32>,
    quarantined_va: Vec<(TlbInvalidateTicket, u64, u64)>,
    lease_head: u32,
    ticket_head: u32,
    dense_skip_before: u64,
    mapped_va_bytes: u64,
    mapped_phys_bytes: u64,
    validations_ok: u64,
    validations_denied: u64,
}

impl ClientVas {
    fn reuse(
        &mut self,
        id: GpuVasId,
        client_id: GpuClientId,
        label: String,
        pdb_phys: u64,
        pdb_from_pool: bool,
        va_base: u64,
    ) {
        self.id = id;
        self.client_id = client_id;
        self.label = label;
        self.pdb_phys = pdb_phys;
        self.pdb_from_pool = pdb_from_pool;
        self.sorted_vas.clear();
        self.sorted_nodes.clear();
        self.quarantined_va.clear();
        self.lease_head = NONE_U32;
        self.ticket_head = NONE_U32;
        self.dense_skip_before = va_base;
        self.mapped_va_bytes = 0;
        self.mapped_phys_bytes = 0;
        self.validations_ok = 0;
        self.validations_denied = 0;
    }

    #[inline]
    fn map_floor(&self, gpu_va: u64) -> Option<u32> {
        let pos = self.sorted_vas.partition_point(|&v| v <= gpu_va);
        (pos > 0).then(|| self.sorted_nodes[pos - 1])
    }

    #[inline]
    fn map_find_pos(&self, gpu_va: u64) -> Option<usize> {
        self.sorted_vas.binary_search(&gpu_va).ok()
    }

    fn va_overlaps_any(&self, map_slots: &[MappingNode], start: u64, end: u64) -> bool {
        if !self.sorted_vas.is_empty() {
            let pos = self.sorted_vas.partition_point(|&v| v < start);
            if pos < self.sorted_vas.len() && self.sorted_vas[pos] < end {
                return true;
            }
            if pos > 0
                && map_slots[self.sorted_nodes[pos - 1] as usize]
                    .mapping
                    .gpu_va_end()
                    > start
            {
                return true;
            }
        }
        if !self.quarantined_va.is_empty() {
            // `quarantined_va` is sorted ascending by start address.
            let pos = self.quarantined_va.partition_point(|&(_, qs, _)| qs < end);
            if pos > 0 {
                let &(_, q_start, q_size) = &self.quarantined_va[pos - 1];
                if q_start < end && start < q_start + q_size {
                    return true;
                }
            }
        }
        false
    }

    fn alloc_va_range(
        &self,
        map_slots: &[MappingNode],
        va_base: u64,
        va_limit: u64,
        guard_gap: u64,
        size: u64,
        align: u64,
    ) -> Result<(u64, u64), GpuVasError> {
        let start_from = self.dense_skip_before.max(va_base);
        let mut map_pos = self.sorted_vas.partition_point(|&v| v <= start_from);
        if map_pos > 0 {
            let prev_idx = self.sorted_nodes[map_pos - 1];
            if map_slots[prev_idx as usize]
                .mapping
                .gpu_va_end()
                .saturating_add(guard_gap)
                > start_from
            {
                map_pos -= 1;
            }
        }
        let mut q_idx = self.quarantined_va.partition_point(|&(_, qs, qsz)| {
            qs.saturating_add(qsz).saturating_add(guard_gap) <= start_from
        });
        let res_start = GPU_VA_RESERVED_PDES;
        let res_end = GPU_VA_RESERVED_PDES + GPU_VA_RESERVED_SIZE;
        let res_in_window = res_start < va_limit && res_end > va_base;
        let mut res_pending = res_in_window && res_end.saturating_add(guard_gap) > start_from;

        let mut cand = align_up_checked(start_from, align).ok_or(GpuVasError::AddressOverflow)?;
        let mut floor_4k = start_from;
        let mut no_4k_gap = true;

        loop {
            let map_start = self.sorted_vas.get(map_pos).copied().unwrap_or(u64::MAX);
            let q_start = self
                .quarantined_va
                .get(q_idx)
                .map_or(u64::MAX, |&(_, qs, _)| qs);
            let res_cand = if res_pending { res_start } else { u64::MAX };

            let occ_start = map_start.min(q_start).min(res_cand);
            if occ_start == u64::MAX {
                break;
            }
            let occ_end = if occ_start == map_start {
                let node_idx = self.sorted_nodes[map_pos];
                map_pos += 1;
                map_slots[node_idx as usize].mapping.gpu_va_end()
            } else if occ_start == q_start {
                let end = q_start + self.quarantined_va[q_idx].2;
                q_idx += 1;
                end
            } else {
                res_pending = false;
                res_end
            };

            let need_end = cand
                .checked_add(size)
                .and_then(|e| e.checked_add(guard_gap))
                .ok_or(GpuVasError::VaSpaceExhausted { vas_id: self.id })?;
            if need_end <= occ_start {
                let had_4k_hole = floor_4k
                    .checked_add(PAGE_4K)
                    .and_then(|x| x.checked_add(guard_gap))
                    .is_some_and(|need| need <= cand);
                let new_dense = if no_4k_gap && !had_4k_hole {
                    self.dense_skip_before
                        .max(cand.saturating_add(size).saturating_add(guard_gap))
                } else {
                    self.dense_skip_before
                };
                return Ok((cand, new_dense));
            }
            if floor_4k
                .checked_add(PAGE_4K)
                .and_then(|x| x.checked_add(guard_gap))
                .is_some_and(|need| need <= occ_start)
            {
                no_4k_gap = false;
            }
            let min_after = occ_end
                .checked_add(guard_gap)
                .ok_or(GpuVasError::VaSpaceExhausted { vas_id: self.id })?;
            if floor_4k < min_after {
                floor_4k = min_after;
            }
            if cand < min_after {
                cand = align_up_checked(min_after, align)
                    .ok_or(GpuVasError::VaSpaceExhausted { vas_id: self.id })?;
            }
        }

        let cand_end = cand
            .checked_add(size)
            .ok_or(GpuVasError::VaSpaceExhausted { vas_id: self.id })?;
        if cand_end <= va_limit {
            let had_4k_hole = floor_4k
                .checked_add(PAGE_4K)
                .and_then(|x| x.checked_add(guard_gap))
                .is_some_and(|need| need <= cand);
            let new_dense = if no_4k_gap && !had_4k_hole {
                self.dense_skip_before
                    .max(cand_end.saturating_add(guard_gap))
            } else {
                self.dense_skip_before
            };
            Ok((cand, new_dense))
        } else {
            Err(GpuVasError::VaSpaceExhausted { vas_id: self.id })
        }
    }

    fn prev_interval_end_before(
        &self,
        map_slots: &[MappingNode],
        gpu_va: u64,
        va_base: u64,
        va_limit: u64,
    ) -> u64 {
        let mut best_end = 0u64;
        if gpu_va > 0
            && let Some(prev) = self.map_floor(gpu_va - 1)
        {
            best_end = best_end.max(map_slots[prev as usize].mapping.gpu_va_end());
        }
        let q_pos = self
            .quarantined_va
            .partition_point(|&(_, qs, _)| qs < gpu_va);
        if q_pos > 0 {
            let &(_, qs, qsz) = &self.quarantined_va[q_pos - 1];
            best_end = best_end.max(qs + qsz);
        }
        let res_start = GPU_VA_RESERVED_PDES;
        let res_end = GPU_VA_RESERVED_PDES + GPU_VA_RESERVED_SIZE;
        if res_start < va_limit && res_end > va_base && res_start < gpu_va {
            best_end = best_end.max(res_end);
        }
        best_end
    }
}

/// Manages isolated per-client GPU Virtual Address Spaces, physical VRAM/sysmem confinement,
/// two-phase TLB-invalidation fencing, and fail-closed GPU VA submission validation.
pub struct GpuVasManager {
    config: GpuVasConfig,
    pdb_pool: Option<PdbPool>,
    next_vas_id: u64,
    next_ticket_id: u64,
    vas_slots: Vec<ClientVas>,
    free_vas_slots: Vec<usize>,
    vas_lookup: Vec<(u64, usize)>,
    map_slots: Vec<MappingNode>,
    free_map_head: u32,
    lease_slots: Vec<LeaseSlot>,
    free_lease_head: u32,
    aperture_roots: [u32; 3],
    active_lease_count: usize,
    quarantined_lease_count: usize,
    quarantined_phys_bytes_total: u64,
    pending_slots: Vec<PendingTlbSlot>,
    free_pending_head: u32,
    pending_buckets: Vec<u32>,
    pending_count: usize,
    total_vases_created: u64,
    total_vases_destroyed: u64,
    total_validations_ok: u64,
    total_validations_denied: u64,
    total_alias_conflicts: u64,
    total_quarantine_rejections: u64,
}

impl Default for GpuVasManager {
    fn default() -> Self {
        Self::new(GpuVasConfig::default()).expect("default GpuVasConfig is valid")
    }
}

impl GpuVasManager {
    /// Creates a new manager with validated address-window, guard-gap, and capacity rules.
    pub fn new(config: GpuVasConfig) -> Result<Self, GpuVasError> {
        if config.va_base == 0 || (config.va_base & (PAGE_4K - 1)) != 0 {
            return Err(GpuVasError::InvalidConfig(
                "va_base must be non-zero and 4 KiB aligned",
            ));
        }
        if config.va_limit <= config.va_base
            || (config.va_limit & (PAGE_4K - 1)) != 0
            || config.va_limit > TURING_VA_LIMIT
        {
            return Err(GpuVasError::InvalidConfig(
                "va_limit must exceed va_base, be 4 KiB aligned, and fit in 49 bits",
            ));
        }
        if config.guard_gap < GPU_VA_MIN_GUARD_GAP || (config.guard_gap & (PAGE_4K - 1)) != 0 {
            return Err(GpuVasError::InvalidConfig(
                "guard_gap must be >= 4 KiB and 4 KiB aligned",
            ));
        }
        if config.max_vases == 0 || config.max_mappings_per_vas == 0 {
            return Err(GpuVasError::InvalidConfig(
                "max_vases and max_mappings_per_vas must be non-zero",
            ));
        }
        Ok(Self {
            config,
            pdb_pool: None,
            next_vas_id: 1,
            next_ticket_id: 1,
            vas_slots: Vec::with_capacity(config.max_vases.min(64)),
            free_vas_slots: Vec::new(),
            vas_lookup: Vec::with_capacity(config.max_vases.min(64)),
            map_slots: Vec::new(),
            free_map_head: NONE_U32,
            lease_slots: Vec::new(),
            free_lease_head: NONE_U32,
            aperture_roots: [NONE_U32; 3],
            active_lease_count: 0,
            quarantined_lease_count: 0,
            quarantined_phys_bytes_total: 0,
            pending_slots: Vec::new(),
            free_pending_head: NONE_U32,
            pending_buckets: alloc::vec![NONE_U32; 64],
            pending_count: 0,
            total_vases_created: 0,
            total_vases_destroyed: 0,
            total_validations_ok: 0,
            total_validations_denied: 0,
            total_alias_conflicts: 0,
            total_quarantine_rejections: 0,
        })
    }

    #[inline]
    fn vas_slot_of(&self, vas_id: GpuVasId) -> Option<usize> {
        if self.vas_lookup.len() <= 8 {
            for &(id, slot) in &self.vas_lookup {
                if id == vas_id.0 {
                    return Some(slot);
                }
            }
            return None;
        }
        let pos = self
            .vas_lookup
            .binary_search_by_key(&vas_id.0, |&(id, _)| id)
            .ok()?;
        Some(self.vas_lookup[pos].1)
    }

    /// Attaches a physical VRAM page pool for automatic per-client root PDB allocation and reuse.
    pub fn with_pdb_pool(mut self, base: u64, limit: u64) -> Result<Self, GpuVasError> {
        self.pdb_pool = Some(PdbPool::new(base, limit)?);
        Ok(self)
    }

    /// Returns the number of free 4 KiB root PDB pages remaining in the attached pool, if any.
    pub fn pdb_pool_available_pages(&self) -> Option<u64> {
        self.pdb_pool.as_ref().map(PdbPool::available_pages)
    }

    /// Creates an isolated GPU VAS bound to an explicit caller-allocated 4 KiB-aligned root PDB.
    pub fn create_vas(
        &mut self,
        client_id: GpuClientId,
        pdb_phys: u64,
        label: impl Into<String>,
    ) -> Result<GpuVasId, GpuVasError> {
        self.create_vas_inner(client_id, pdb_phys, false, label.into())
    }

    /// Allocates a distinct 4 KiB root PDB from the configured PDB pool and creates a client VAS.
    pub fn create_vas_from_pool(
        &mut self,
        client_id: GpuClientId,
        label: impl Into<String>,
    ) -> Result<(GpuVasId, u64), GpuVasError> {
        if client_id.0 == 0 {
            return Err(GpuVasError::InvalidClientId);
        }
        if self.vas_lookup.len() >= self.config.max_vases {
            return Err(GpuVasError::MaxVasesReached {
                limit: self.config.max_vases,
            });
        }
        let pdb_phys = self
            .pdb_pool
            .as_mut()
            .ok_or(GpuVasError::PdbPoolExhausted)?
            .alloc()?;
        match self.create_vas_inner(client_id, pdb_phys, true, label.into()) {
            Ok(id) => Ok((id, pdb_phys)),
            Err(err) => {
                if let Some(pool) = self.pdb_pool.as_mut() {
                    pool.free(pdb_phys);
                }
                Err(err)
            }
        }
    }

    fn create_vas_inner(
        &mut self,
        client_id: GpuClientId,
        pdb_phys: u64,
        pdb_from_pool: bool,
        label: String,
    ) -> Result<GpuVasId, GpuVasError> {
        if client_id.0 == 0 {
            return Err(GpuVasError::InvalidClientId);
        }
        if self.vas_lookup.len() >= self.config.max_vases {
            return Err(GpuVasError::MaxVasesReached {
                limit: self.config.max_vases,
            });
        }
        if pdb_phys == 0 || (pdb_phys & (PAGE_4K - 1)) != 0 {
            return Err(GpuVasError::InvalidPdb(pdb_phys));
        }
        if pdb_phys >= TURING_PA_LIMIT {
            return Err(GpuVasError::AddressOverflow);
        }
        let pdb_in_use = self
            .vas_lookup
            .iter()
            .any(|&(_, idx)| self.vas_slots[idx].pdb_phys == pdb_phys)
            || (self.pending_count > 0
                && self
                    .pending_slots
                    .iter()
                    .any(|op| op.active && op.pdb_phys == pdb_phys));
        if pdb_in_use {
            return Err(GpuVasError::DuplicatePdb(pdb_phys));
        }

        let vas_id = GpuVasId(self.next_vas_id);
        self.next_vas_id = self.next_vas_id.saturating_add(1);
        let slot_idx = if let Some(idx) = self.free_vas_slots.pop() {
            self.vas_slots[idx].reuse(
                vas_id,
                client_id,
                label,
                pdb_phys,
                pdb_from_pool,
                self.config.va_base,
            );
            idx
        } else {
            let idx = self.vas_slots.len();
            self.vas_slots.push(ClientVas {
                id: vas_id,
                client_id,
                label,
                pdb_phys,
                pdb_from_pool,
                sorted_vas: Vec::new(),
                sorted_nodes: Vec::new(),
                quarantined_va: Vec::new(),
                lease_head: NONE_U32,
                ticket_head: NONE_U32,
                dense_skip_before: self.config.va_base,
                mapped_va_bytes: 0,
                mapped_phys_bytes: 0,
                validations_ok: 0,
                validations_denied: 0,
            });
            idx
        };
        self.vas_lookup.push((vas_id.0, slot_idx));
        self.total_vases_created = self.total_vases_created.saturating_add(1);
        Ok(vas_id)
    }

    /// Returns the distinct root PDB physical address of an active VAS.
    pub fn pdb_phys(&self, vas_id: GpuVasId) -> Result<u64, GpuVasError> {
        let idx = self
            .vas_slot_of(vas_id)
            .ok_or(GpuVasError::UnknownVas(vas_id))?;
        Ok(self.vas_slots[idx].pdb_phys)
    }

    /// Allocates a non-overlapping aligned GPU VA range with guard gaps in `req.vas_id` and maps
    /// `req.phys` into it after checking physical confinement across all clients.
    pub fn map_auto(&mut self, req: &GpuMapRequest) -> Result<GpuVasHandle, GpuVasError> {
        self.validate_map_request(req)?;
        let align = req.page_size.bytes();
        let (vas_slot, gpu_va, new_dense) = {
            let vas_slot = self
                .vas_slot_of(req.vas_id)
                .ok_or(GpuVasError::UnknownVas(req.vas_id))?;
            let vas = &self.vas_slots[vas_slot];
            if vas.sorted_vas.len() >= self.config.max_mappings_per_vas {
                return Err(GpuVasError::MaxMappingsReached {
                    vas_id: req.vas_id,
                    limit: self.config.max_mappings_per_vas,
                });
            }
            let (gpu_va, new_dense) = vas.alloc_va_range(
                &self.map_slots,
                self.config.va_base,
                self.config.va_limit,
                self.config.guard_gap,
                req.phys.size,
                align,
            )?;
            (vas_slot, gpu_va, new_dense)
        };
        self.check_physical_confinement(req)?;
        let handle = self.insert_mapping_in_slot(vas_slot, gpu_va, req);
        self.vas_slots[vas_slot].dense_skip_before = new_dense;
        Ok(handle)
    }

    /// Maps `req.phys` at an explicit page-aligned `gpu_va` inside `req.vas_id`, failing closed on
    /// out-of-window VAs, GSP reserved-PDE overlap, local VA overlap, or physical aliasing.
    pub fn map_fixed(
        &mut self,
        gpu_va: u64,
        req: &GpuMapRequest,
    ) -> Result<GpuVasHandle, GpuVasError> {
        self.validate_map_request(req)?;
        let align = req.page_size.bytes();
        if (gpu_va & (align - 1)) != 0 {
            return Err(GpuVasError::MisalignedAddress {
                addr: gpu_va,
                align,
            });
        }
        let end = gpu_va
            .checked_add(req.phys.size)
            .ok_or(GpuVasError::AddressOverflow)?;
        if gpu_va < self.config.va_base || end > self.config.va_limit {
            return Err(GpuVasError::VaOutOfWindow {
                gpu_va,
                size: req.phys.size,
            });
        }
        let res_start = GPU_VA_RESERVED_PDES;
        let res_end = GPU_VA_RESERVED_PDES + GPU_VA_RESERVED_SIZE;
        if gpu_va < res_end && end > res_start {
            return Err(GpuVasError::VaOutOfWindow {
                gpu_va,
                size: req.phys.size,
            });
        }
        let vas_slot = self
            .vas_slot_of(req.vas_id)
            .ok_or(GpuVasError::UnknownVas(req.vas_id))?;
        {
            let vas = &self.vas_slots[vas_slot];
            if vas.sorted_vas.len() >= self.config.max_mappings_per_vas {
                return Err(GpuVasError::MaxMappingsReached {
                    vas_id: req.vas_id,
                    limit: self.config.max_mappings_per_vas,
                });
            }
            if vas.va_overlaps_any(&self.map_slots, gpu_va, end) {
                return Err(GpuVasError::VaOverlap { gpu_va });
            }
        }
        self.check_physical_confinement(req)?;
        Ok(self.insert_mapping_in_slot(vas_slot, gpu_va, req))
    }

    fn validate_map_request(&self, req: &GpuMapRequest) -> Result<(), GpuVasError> {
        req.flags.validate()?;
        if req.allow_shared_ro && req.flags.writable {
            return Err(GpuVasError::InvalidFlags);
        }
        let page_bytes = req.page_size.bytes();
        if req.phys.size == 0 || (req.phys.size & (page_bytes - 1)) != 0 {
            return Err(GpuVasError::MisalignedSize {
                size: req.phys.size,
                align: page_bytes,
            });
        }
        if (req.phys.phys_base & (page_bytes - 1)) != 0 {
            return Err(GpuVasError::MisalignedAddress {
                addr: req.phys.phys_base,
                align: page_bytes,
            });
        }
        let end = req
            .phys
            .phys_base
            .checked_add(req.phys.size)
            .ok_or(GpuVasError::AddressOverflow)?;
        if end > TURING_PA_LIMIT {
            return Err(GpuVasError::AddressOverflow);
        }
        Ok(())
    }

    fn check_physical_confinement(&mut self, req: &GpuMapRequest) -> Result<(), GpuVasError> {
        let root = self.aperture_roots[req.phys.aperture as usize];
        if root == NONE_U32 {
            return Ok(());
        }
        let req_start = req.phys.phys_base;
        let req_end = req.phys.phys_end();
        let mut stack = [NONE_U32; 64];
        let mut sp = 0usize;
        let mut cur = root;
        while cur != NONE_U32 || sp > 0 {
            while cur != NONE_U32 {
                if self.lease_slots[cur as usize].max_end <= req_start {
                    break;
                }
                stack[sp] = cur;
                sp += 1;
                cur = self.lease_slots[cur as usize].avl.left;
            }
            if sp == 0 {
                break;
            }
            sp -= 1;
            let node_idx = stack[sp];
            let slot = &self.lease_slots[node_idx as usize];
            if slot.span.phys_base < req_end && req_start < slot.span.phys_end() {
                match slot.state {
                    LeaseState::PendingTlbInvalidate { ticket } => {
                        self.total_quarantine_rejections =
                            self.total_quarantine_rejections.saturating_add(1);
                        return Err(GpuVasError::PhysicalRangeQuarantined { ticket });
                    }
                    LeaseState::Mapped => {
                        let shared_ro_allowed = !slot.writable
                            && !req.flags.writable
                            && slot.allow_shared_ro
                            && req.allow_shared_ro;
                        if !shared_ro_allowed {
                            self.total_alias_conflicts =
                                self.total_alias_conflicts.saturating_add(1);
                            return Err(GpuVasError::PhysicalAliasConflict {
                                existing_vas: slot.owner_vas,
                            });
                        }
                    }
                }
            }
            if slot.span.phys_base < req_end {
                let right = slot.avl.right;
                if right != NONE_U32 && self.lease_slots[right as usize].max_end > req_start {
                    cur = right;
                }
            }
        }
        Ok(())
    }

    fn alloc_lease_slot(&mut self, mut rec: LeaseSlot) -> u32 {
        rec.active = true;
        rec.max_end = rec.span.phys_end();
        if self.free_lease_head != NONE_U32 {
            let idx = self.free_lease_head;
            self.free_lease_head = self.lease_slots[idx as usize].avl.left;
            self.lease_slots[idx as usize] = rec;
            idx
        } else {
            let idx = self.lease_slots.len() as u32;
            self.lease_slots.push(rec);
            idx
        }
    }

    #[inline]
    fn free_lease_slot(&mut self, idx: u32) {
        let next = self.free_lease_head;
        let slot = &mut self.lease_slots[idx as usize];
        slot.active = false;
        slot.avl = AvlLinks::EMPTY;
        slot.avl.left = next;
        slot.vas_prev = NONE_U32;
        slot.vas_next = NONE_U32;
        slot.ticket_prev = NONE_U32;
        slot.ticket_next = NONE_U32;
        self.free_lease_head = idx;
    }

    fn insert_lease_into_tree(&mut self, aperture: GpuMemAperture, slot_idx: u32) {
        let root = &mut self.aperture_roots[aperture as usize];
        if *root == NONE_U32 {
            *root = slot_idx;
            return;
        }
        let key_base = self.lease_slots[slot_idx as usize].span.phys_base;
        let mut cur = *root;
        let mut parent = NONE_U32;
        let mut go_left = false;
        while cur != NONE_U32 {
            parent = cur;
            let c_base = self.lease_slots[cur as usize].span.phys_base;
            if (key_base, slot_idx) < (c_base, cur) {
                go_left = true;
                cur = self.lease_slots[cur as usize].avl.left;
            } else {
                go_left = false;
                cur = self.lease_slots[cur as usize].avl.right;
            }
        }
        self.lease_slots[slot_idx as usize].avl.parent = parent;
        if go_left {
            self.lease_slots[parent as usize].avl.left = slot_idx;
        } else {
            self.lease_slots[parent as usize].avl.right = slot_idx;
        }
        avl_rebalance(&mut self.lease_slots, root, parent);
    }

    fn remove_lease_from_tree(&mut self, aperture: GpuMemAperture, slot_idx: u32) {
        let root = &mut self.aperture_roots[aperture as usize];
        avl_detach(&mut self.lease_slots, root, slot_idx);
    }

    fn alloc_map_node(&mut self, mapping: GpuVaMapping, lease_slot: u32) -> u32 {
        let node = MappingNode {
            active: true,
            mapping,
            lease_slot,
            next_free: NONE_U32,
        };
        if self.free_map_head != NONE_U32 {
            let idx = self.free_map_head;
            self.free_map_head = self.map_slots[idx as usize].next_free;
            self.map_slots[idx as usize] = node;
            idx
        } else {
            let idx = self.map_slots.len() as u32;
            self.map_slots.push(node);
            idx
        }
    }

    #[inline]
    fn free_map_node(&mut self, idx: u32) {
        let next = self.free_map_head;
        let slot = &mut self.map_slots[idx as usize];
        slot.active = false;
        slot.next_free = next;
        self.free_map_head = idx;
    }

    fn insert_mapping_node(&mut self, vas_slot: usize, node_idx: u32, gpu_va: u64) {
        let vas = &mut self.vas_slots[vas_slot];
        if vas.sorted_vas.last().is_none_or(|&last| last < gpu_va) {
            vas.sorted_vas.push(gpu_va);
            vas.sorted_nodes.push(node_idx);
        } else {
            let pos = vas.sorted_vas.partition_point(|&v| v < gpu_va);
            vas.sorted_vas.insert(pos, gpu_va);
            vas.sorted_nodes.insert(pos, node_idx);
        }
    }

    fn insert_mapping_in_slot(
        &mut self,
        vas_slot: usize,
        gpu_va: u64,
        req: &GpuMapRequest,
    ) -> GpuVasHandle {
        let old_vas_head = self.vas_slots[vas_slot].lease_head;
        let lease_slot = self.alloc_lease_slot(LeaseSlot {
            avl: AvlLinks::EMPTY,
            max_end: req.phys.phys_end(),
            active: true,
            span: req.phys,
            owner_vas: req.vas_id,
            writable: req.flags.writable,
            allow_shared_ro: req.allow_shared_ro,
            state: LeaseState::Mapped,
            vas_prev: NONE_U32,
            vas_next: old_vas_head,
            ticket_prev: NONE_U32,
            ticket_next: NONE_U32,
        });
        if old_vas_head != NONE_U32 {
            self.lease_slots[old_vas_head as usize].vas_prev = lease_slot;
        }
        self.vas_slots[vas_slot].lease_head = lease_slot;
        self.insert_lease_into_tree(req.phys.aperture, lease_slot);
        self.active_lease_count += 1;

        let mapping = GpuVaMapping {
            gpu_va,
            phys: req.phys,
            page_size: req.page_size,
            flags: req.flags,
            allow_shared_ro: req.allow_shared_ro,
        };
        let node_idx = self.alloc_map_node(mapping, lease_slot);
        self.insert_mapping_node(vas_slot, node_idx, gpu_va);

        let vas = &mut self.vas_slots[vas_slot];
        vas.mapped_va_bytes = vas.mapped_va_bytes.saturating_add(req.phys.size);
        vas.mapped_phys_bytes = vas.mapped_phys_bytes.saturating_add(req.phys.size);

        GpuVasHandle {
            vas_id: req.vas_id,
            gpu_va,
            size: req.phys.size,
        }
    }

    fn unlink_lease_from_vas(&mut self, vas_slot: usize, lease_slot: u32) {
        let prev = self.lease_slots[lease_slot as usize].vas_prev;
        let next = self.lease_slots[lease_slot as usize].vas_next;
        if prev != NONE_U32 {
            self.lease_slots[prev as usize].vas_next = next;
        } else {
            self.vas_slots[vas_slot].lease_head = next;
        }
        if next != NONE_U32 {
            self.lease_slots[next as usize].vas_prev = prev;
        }
        self.lease_slots[lease_slot as usize].vas_prev = NONE_U32;
        self.lease_slots[lease_slot as usize].vas_next = NONE_U32;
    }

    fn insert_pending_op(&mut self, mut op: PendingTlbSlot) -> u32 {
        op.active = true;
        let slot_idx = if self.free_pending_head != NONE_U32 {
            let idx = self.free_pending_head;
            self.free_pending_head = self.pending_slots[idx as usize].lease_head;
            self.pending_slots[idx as usize] = op;
            idx
        } else {
            let idx = self.pending_slots.len() as u32;
            self.pending_slots.push(op);
            idx
        };

        if (self.pending_count + 1) * 4 > self.pending_buckets.len() * 3 {
            let new_cap = (self.pending_buckets.len() * 2).max(64);
            let mut new_buckets = alloc::vec![NONE_U32; new_cap];
            let mask = new_cap - 1;
            for (idx, p) in self.pending_slots.iter().enumerate() {
                if p.active {
                    let mut pos = (mix64(p.ticket.0) as usize) & mask;
                    while new_buckets[pos] != NONE_U32 {
                        pos = (pos + 1) & mask;
                    }
                    new_buckets[pos] = idx as u32;
                }
            }
            self.pending_buckets = new_buckets;
        }
        let mask = self.pending_buckets.len() - 1;
        let mut pos = (mix64(op.ticket.0) as usize) & mask;
        while self.pending_buckets[pos] != NONE_U32 {
            pos = (pos + 1) & mask;
        }
        self.pending_buckets[pos] = slot_idx;
        self.pending_count += 1;
        slot_idx
    }

    fn remove_pending_slot(&mut self, ticket: TlbInvalidateTicket) -> Option<PendingTlbSlot> {
        let mask = self.pending_buckets.len() - 1;
        let mut hole = (mix64(ticket.0) as usize) & mask;
        let slot_idx = loop {
            let slot = self.pending_buckets[hole];
            if slot == NONE_U32 {
                return None;
            }
            if self.pending_slots[slot as usize].ticket == ticket {
                break slot;
            }
            hole = (hole + 1) & mask;
        };

        let mut cur = (hole + 1) & mask;
        loop {
            let slot = self.pending_buckets[cur];
            if slot == NONE_U32 {
                self.pending_buckets[hole] = NONE_U32;
                break;
            }
            let home = (mix64(self.pending_slots[slot as usize].ticket.0) as usize) & mask;
            if (hole.wrapping_sub(home) & mask) < (cur.wrapping_sub(home) & mask) {
                self.pending_buckets[hole] = slot;
                hole = cur;
            }
            cur = (cur + 1) & mask;
        }

        let copy = self.pending_slots[slot_idx as usize];
        let next_free = self.free_pending_head;
        let slot = &mut self.pending_slots[slot_idx as usize];
        slot.active = false;
        slot.lease_head = next_free;
        slot.vas_ticket_prev = NONE_U32;
        slot.vas_ticket_next = NONE_U32;
        self.free_pending_head = slot_idx;
        self.pending_count = self.pending_count.saturating_sub(1);
        Some(copy)
    }

    fn link_pending_to_vas(&mut self, vas_slot: usize, op_slot: u32) {
        let old_head = self.vas_slots[vas_slot].ticket_head;
        self.pending_slots[op_slot as usize].vas_ticket_prev = NONE_U32;
        self.pending_slots[op_slot as usize].vas_ticket_next = old_head;
        if old_head != NONE_U32 {
            self.pending_slots[old_head as usize].vas_ticket_prev = op_slot;
        }
        self.vas_slots[vas_slot].ticket_head = op_slot;
    }

    fn unlink_pending_from_vas(&mut self, vas_slot: usize, op: &PendingTlbSlot) {
        if op.vas_ticket_prev != NONE_U32 {
            self.pending_slots[op.vas_ticket_prev as usize].vas_ticket_next = op.vas_ticket_next;
        } else {
            self.vas_slots[vas_slot].ticket_head = op.vas_ticket_next;
        }
        if op.vas_ticket_next != NONE_U32 {
            self.pending_slots[op.vas_ticket_next as usize].vas_ticket_prev = op.vas_ticket_prev;
        }
    }

    fn clear_vas_mappings(&mut self, vas_slot: usize) {
        self.vas_slots[vas_slot].sorted_vas.clear();
        while let Some(idx) = self.vas_slots[vas_slot].sorted_nodes.pop() {
            self.free_map_node(idx);
        }
    }

    /// Phase 1 of two-phase unmap: immediately removes `gpu_va` from `vas_id` so subsequent GPU
    /// submissions fail closed, while quarantining both the VA slot and backing physical pages
    /// until [`Self::confirm_tlb_invalidate`] acknowledges the hardware TLB flush.
    pub fn begin_unmap(
        &mut self,
        vas_id: GpuVasId,
        gpu_va: u64,
    ) -> Result<TlbInvalidateTicket, GpuVasError> {
        let vas_slot = self
            .vas_slot_of(vas_id)
            .ok_or(GpuVasError::UnknownVas(vas_id))?;
        let map_pos = self.vas_slots[vas_slot]
            .map_find_pos(gpu_va)
            .ok_or(GpuVasError::UnmappedAddress { vas_id, gpu_va })?;
        let node_idx = self.vas_slots[vas_slot].sorted_nodes[map_pos];
        let mapping = self.map_slots[node_idx as usize].mapping;
        let lease_slot = self.map_slots[node_idx as usize].lease_slot;

        if map_pos + 1 == self.vas_slots[vas_slot].sorted_vas.len() {
            self.vas_slots[vas_slot].sorted_vas.pop();
            self.vas_slots[vas_slot].sorted_nodes.pop();
        } else {
            self.vas_slots[vas_slot].sorted_vas.remove(map_pos);
            self.vas_slots[vas_slot].sorted_nodes.remove(map_pos);
        }
        self.free_map_node(node_idx);

        let ticket = TlbInvalidateTicket(self.next_ticket_id);
        self.next_ticket_id = self.next_ticket_id.saturating_add(1);

        {
            let vas = &mut self.vas_slots[vas_slot];
            vas.mapped_va_bytes = vas.mapped_va_bytes.saturating_sub(mapping.phys.size);
            vas.mapped_phys_bytes = vas.mapped_phys_bytes.saturating_sub(mapping.phys.size);
            let q_pos = vas
                .quarantined_va
                .partition_point(|&(_, qs, _)| qs < gpu_va);
            vas.quarantined_va
                .insert(q_pos, (ticket, gpu_va, mapping.phys.size));
        }

        let pdb_phys = self.vas_slots[vas_slot].pdb_phys;
        let lease = &mut self.lease_slots[lease_slot as usize];
        lease.state = LeaseState::PendingTlbInvalidate { ticket };
        lease.ticket_prev = NONE_U32;
        lease.ticket_next = NONE_U32;
        self.active_lease_count = self.active_lease_count.saturating_sub(1);
        self.quarantined_lease_count += 1;
        self.quarantined_phys_bytes_total = self
            .quarantined_phys_bytes_total
            .saturating_add(mapping.phys.size);

        let op_slot = self.insert_pending_op(PendingTlbSlot {
            active: true,
            ticket,
            vas_id,
            pdb_phys,
            kind: PendingTlbKind::Unmap {
                gpu_va,
                va_bytes: mapping.phys.size,
            },
            lease_head: lease_slot,
            vas_ticket_prev: NONE_U32,
            vas_ticket_next: NONE_U32,
        });
        self.link_pending_to_vas(vas_slot, op_slot);
        Ok(ticket)
    }

    /// Phase 1 of asynchronous two-phase VAS teardown: removes `vas_id` from active execution
    /// immediately and quarantines all remaining physical spans and the root PDB until hardware
    /// TLB invalidation confirms `ticket`.
    pub fn begin_destroy_vas(
        &mut self,
        vas_id: GpuVasId,
    ) -> Result<TlbInvalidateTicket, GpuVasError> {
        let lookup_pos = self
            .vas_lookup
            .binary_search_by_key(&vas_id.0, |&(id, _)| id)
            .map_err(|_| GpuVasError::UnknownVas(vas_id))?;
        let vas_slot = self.vas_lookup.remove(lookup_pos).1;

        let ticket = TlbInvalidateTicket(self.next_ticket_id);
        self.next_ticket_id = self.next_ticket_id.saturating_add(1);

        let mut va_bytes = self.vas_slots[vas_slot].mapped_va_bytes;
        for &(_, _, q_sz) in &self.vas_slots[vas_slot].quarantined_va {
            va_bytes = va_bytes.saturating_add(q_sz);
        }
        let pdb_phys = self.vas_slots[vas_slot].pdb_phys;
        let pdb_from_pool = self.vas_slots[vas_slot].pdb_from_pool;
        let mut ticket_cur = self.vas_slots[vas_slot].ticket_head;
        let mut lease_cur = self.vas_slots[vas_slot].lease_head;

        self.clear_vas_mappings(vas_slot);
        self.vas_slots[vas_slot].quarantined_va.clear();
        self.vas_slots[vas_slot].label.clear();
        self.vas_slots[vas_slot].lease_head = NONE_U32;
        self.vas_slots[vas_slot].ticket_head = NONE_U32;
        self.free_vas_slots.push(vas_slot);

        // Supersede any earlier single-mapping pending tickets for this VAS under the full-PDB flush.
        while ticket_cur != NONE_U32 {
            let next_ticket = self.pending_slots[ticket_cur as usize].vas_ticket_next;
            let old_t = self.pending_slots[ticket_cur as usize].ticket;
            let _ = self.remove_pending_slot(old_t);
            ticket_cur = next_ticket;
        }

        let mut new_lease_head = NONE_U32;
        while lease_cur != NONE_U32 {
            let next_lease = self.lease_slots[lease_cur as usize].vas_next;
            let lease = &mut self.lease_slots[lease_cur as usize];
            if lease.state == LeaseState::Mapped {
                self.active_lease_count = self.active_lease_count.saturating_sub(1);
                self.quarantined_lease_count += 1;
                self.quarantined_phys_bytes_total = self
                    .quarantined_phys_bytes_total
                    .saturating_add(lease.span.size);
            }
            lease.state = LeaseState::PendingTlbInvalidate { ticket };
            lease.vas_prev = NONE_U32;
            lease.vas_next = NONE_U32;
            lease.ticket_prev = NONE_U32;
            lease.ticket_next = new_lease_head;
            if new_lease_head != NONE_U32 {
                self.lease_slots[new_lease_head as usize].ticket_prev = lease_cur;
            }
            new_lease_head = lease_cur;
            lease_cur = next_lease;
        }

        let _ = self.insert_pending_op(PendingTlbSlot {
            active: true,
            ticket,
            vas_id,
            pdb_phys,
            kind: PendingTlbKind::DestroyVas {
                pdb_from_pool,
                va_bytes,
            },
            lease_head: new_lease_head,
            vas_ticket_prev: NONE_U32,
            vas_ticket_next: NONE_U32,
        });
        self.total_vases_destroyed = self.total_vases_destroyed.saturating_add(1);
        Ok(ticket)
    }

    /// Phase 2 of two-phase unmap / VAS destroy: confirms hardware TLB invalidation for `ticket`
    /// and releases all quarantined VA ranges, physical backing spans, and (if tearing down a VAS)
    /// the root PDB page for reuse.
    pub fn confirm_tlb_invalidate(
        &mut self,
        ticket: TlbInvalidateTicket,
    ) -> Result<TlbFlushReclaim, GpuVasError> {
        let op = self
            .remove_pending_slot(ticket)
            .ok_or(GpuVasError::UnknownTlbTicket(ticket))?;

        let vas_slot = match op.kind {
            PendingTlbKind::Unmap { gpu_va, .. } => {
                if let Some(vs) = self.vas_slot_of(op.vas_id) {
                    self.unlink_pending_from_vas(vs, &op);
                    let vas = &mut self.vas_slots[vs];
                    if let Ok(q_pos) = vas
                        .quarantined_va
                        .binary_search_by_key(&gpu_va, |&(_, qs, _)| qs)
                    {
                        vas.quarantined_va.remove(q_pos);
                    }
                    let prev_end = vas.prev_interval_end_before(
                        &self.map_slots,
                        gpu_va,
                        self.config.va_base,
                        self.config.va_limit,
                    );
                    vas.dense_skip_before =
                        vas.dense_skip_before.min(prev_end.max(self.config.va_base));
                    Some(vs)
                } else {
                    None
                }
            }
            PendingTlbKind::DestroyVas { .. } => None,
        };

        let mut reclaimed_entries = 0usize;
        let mut reclaimed_phys_bytes = 0u64;
        let mut cur = op.lease_head;
        while cur != NONE_U32 {
            let next = self.lease_slots[cur as usize].ticket_next;
            let ap = self.lease_slots[cur as usize].span.aperture;
            let sz = self.lease_slots[cur as usize].span.size;
            if let Some(vs) = vas_slot {
                self.unlink_lease_from_vas(vs, cur);
            }
            self.remove_lease_from_tree(ap, cur);
            self.free_lease_slot(cur);
            reclaimed_entries += 1;
            reclaimed_phys_bytes = reclaimed_phys_bytes.saturating_add(sz);
            self.quarantined_lease_count = self.quarantined_lease_count.saturating_sub(1);
            self.quarantined_phys_bytes_total =
                self.quarantined_phys_bytes_total.saturating_sub(sz);
            cur = next;
        }

        let (reclaimed_va_bytes, reclaimed_pdb) = match op.kind {
            PendingTlbKind::Unmap { va_bytes, .. } => (va_bytes, false),
            PendingTlbKind::DestroyVas {
                pdb_from_pool,
                va_bytes,
            } => {
                if pdb_from_pool && let Some(pool) = self.pdb_pool.as_mut() {
                    pool.free(op.pdb_phys);
                }
                (va_bytes, pdb_from_pool)
            }
        };

        Ok(TlbFlushReclaim {
            ticket,
            pdb_phys: op.pdb_phys,
            reclaimed_entries,
            reclaimed_phys_bytes,
            reclaimed_va_bytes,
            reclaimed_pdb,
        })
    }

    /// Atomic client-death teardown: destroys `vas_id` after channel quiesce + hardware PDB TLB
    /// flush, unconditionally reclaiming 100% of active mappings, pending unmaps, physical leases,
    /// and its root PDB page with zero leaks.
    pub fn destroy_vas(&mut self, vas_id: GpuVasId) -> Result<VasTeardownReport, GpuVasError> {
        let lookup_pos = self
            .vas_lookup
            .binary_search_by_key(&vas_id.0, |&(id, _)| id)
            .map_err(|_| GpuVasError::UnknownVas(vas_id))?;
        let vas_slot = self.vas_lookup.remove(lookup_pos).1;

        let client_id = self.vas_slots[vas_slot].client_id;
        let pdb_phys = self.vas_slots[vas_slot].pdb_phys;
        let pdb_from_pool = self.vas_slots[vas_slot].pdb_from_pool;
        let reclaimed_mappings = self.vas_slots[vas_slot].sorted_vas.len();
        let mut reclaimed_va_bytes = self.vas_slots[vas_slot].mapped_va_bytes;
        for &(_, _, q_sz) in &self.vas_slots[vas_slot].quarantined_va {
            reclaimed_va_bytes = reclaimed_va_bytes.saturating_add(q_sz);
        }
        let mut ticket_cur = self.vas_slots[vas_slot].ticket_head;
        let mut lease_cur = self.vas_slots[vas_slot].lease_head;

        self.clear_vas_mappings(vas_slot);
        self.vas_slots[vas_slot].quarantined_va.clear();
        self.vas_slots[vas_slot].label.clear();
        self.vas_slots[vas_slot].lease_head = NONE_U32;
        self.vas_slots[vas_slot].ticket_head = NONE_U32;
        self.free_vas_slots.push(vas_slot);

        let mut reclaimed_phys_bytes = 0u64;
        while lease_cur != NONE_U32 {
            let next = self.lease_slots[lease_cur as usize].vas_next;
            let ap = self.lease_slots[lease_cur as usize].span.aperture;
            let sz = self.lease_slots[lease_cur as usize].span.size;
            match self.lease_slots[lease_cur as usize].state {
                LeaseState::Mapped => {
                    self.active_lease_count = self.active_lease_count.saturating_sub(1);
                }
                LeaseState::PendingTlbInvalidate { .. } => {
                    self.quarantined_lease_count = self.quarantined_lease_count.saturating_sub(1);
                    self.quarantined_phys_bytes_total =
                        self.quarantined_phys_bytes_total.saturating_sub(sz);
                }
            }
            reclaimed_phys_bytes = reclaimed_phys_bytes.saturating_add(sz);
            self.remove_lease_from_tree(ap, lease_cur);
            self.free_lease_slot(lease_cur);
            lease_cur = next;
        }

        let mut reclaimed_pending_tickets = 0usize;
        while ticket_cur != NONE_U32 {
            let next = self.pending_slots[ticket_cur as usize].vas_ticket_next;
            let t = self.pending_slots[ticket_cur as usize].ticket;
            if self.remove_pending_slot(t).is_some() {
                reclaimed_pending_tickets += 1;
            }
            ticket_cur = next;
        }

        if pdb_from_pool && let Some(pool) = self.pdb_pool.as_mut() {
            pool.free(pdb_phys);
        }
        self.total_vases_destroyed = self.total_vases_destroyed.saturating_add(1);

        Ok(VasTeardownReport {
            vas_id,
            client_id,
            pdb_phys,
            reclaimed_mappings,
            reclaimed_va_bytes,
            reclaimed_phys_bytes,
            reclaimed_pending_tickets,
        })
    }

    /// Validates a single GPU virtual address range access against `vas_id` fail-closed.
    ///
    /// Rejects unknown/destroyed VASes, zero-length ranges, wrap-around or >49-bit addresses,
    /// unmapped addresses (including addresses mapped only in another client's VAS), out-of-bounds
    /// spans crossing a mapping boundary or guard gap, writes to read-only mappings, and execute
    /// accesses on privileged mappings.
    pub fn validate_va_access(
        &mut self,
        vas_id: GpuVasId,
        gpu_va: u64,
        len: u64,
        access: GpuAccessKind,
    ) -> Result<ValidatedGpuAccess, GpuVasError> {
        let Some(vas_slot) = self.vas_slot_of(vas_id) else {
            self.total_validations_denied = self.total_validations_denied.saturating_add(1);
            return Err(GpuVasError::UnknownVas(vas_id));
        };

        let result = Self::validate_in_vas(
            &self.vas_slots[vas_slot],
            &self.map_slots,
            gpu_va,
            len,
            access,
        );
        let vas = &mut self.vas_slots[vas_slot];
        match result {
            Ok(valid) => {
                vas.validations_ok = vas.validations_ok.saturating_add(1);
                self.total_validations_ok = self.total_validations_ok.saturating_add(1);
                Ok(valid)
            }
            Err(err) => {
                vas.validations_denied = vas.validations_denied.saturating_add(1);
                self.total_validations_denied = self.total_validations_denied.saturating_add(1);
                Err(err)
            }
        }
    }

    fn validate_in_vas_meta<'a>(
        vas: &ClientVas,
        map_slots: &'a [MappingNode],
        gpu_va: u64,
        len: u64,
        access: GpuAccessKind,
    ) -> Result<&'a GpuVaMapping, GpuVasError> {
        if len == 0 {
            return Err(GpuVasError::ZeroLengthAccess);
        }
        if gpu_va >= TURING_VA_LIMIT {
            return Err(GpuVasError::AddressOverflow);
        }
        let end = gpu_va
            .checked_add(len)
            .ok_or(GpuVasError::AddressOverflow)?;
        if end > TURING_VA_LIMIT {
            return Err(GpuVasError::AddressOverflow);
        }

        let Some(node_idx) = vas.map_floor(gpu_va) else {
            return Err(GpuVasError::UnmappedAddress {
                vas_id: vas.id,
                gpu_va,
            });
        };
        let mapping = &map_slots[node_idx as usize].mapping;
        let mapping_end = mapping.gpu_va_end();
        if gpu_va >= mapping_end {
            return Err(GpuVasError::UnmappedAddress {
                vas_id: vas.id,
                gpu_va,
            });
        }
        if end > mapping_end {
            return Err(GpuVasError::OutOfBounds {
                gpu_va,
                len,
                mapping_end,
            });
        }
        if access.is_write() && !mapping.flags.writable {
            return Err(GpuVasError::WriteToReadOnly {
                vas_id: vas.id,
                gpu_va,
            });
        }
        if access == GpuAccessKind::Execute && mapping.flags.privileged {
            return Err(GpuVasError::PrivilegedAccessDenied {
                vas_id: vas.id,
                gpu_va,
            });
        }
        Ok(mapping)
    }

    fn validate_in_vas(
        vas: &ClientVas,
        map_slots: &[MappingNode],
        gpu_va: u64,
        len: u64,
        access: GpuAccessKind,
    ) -> Result<ValidatedGpuAccess, GpuVasError> {
        let mapping = Self::validate_in_vas_meta(vas, map_slots, gpu_va, len, access)?;
        let offset = gpu_va - mapping.gpu_va;
        let phys_addr = mapping.phys.phys_base + offset;
        let pte_raw = mapping.pte_at_offset(offset)?.encode()?;
        Ok(ValidatedGpuAccess {
            vas_id: vas.id,
            pdb_phys: vas.pdb_phys,
            gpu_va,
            phys_addr,
            len,
            aperture: mapping.phys.aperture,
            page_size: mapping.page_size,
            pte_raw,
        })
    }

    /// Validates an access via a capability [`GpuVasHandle`], failing closed with
    /// [`GpuVasError::ForeignVasHandle`] if a client presents another VAS's handle.
    pub fn validate_handle(
        &mut self,
        submitting_vas: GpuVasId,
        handle: GpuVasHandle,
        offset: u64,
        len: u64,
        access: GpuAccessKind,
    ) -> Result<ValidatedGpuAccess, GpuVasError> {
        if handle.vas_id != submitting_vas {
            self.total_validations_denied = self.total_validations_denied.saturating_add(1);
            if let Some(vs) = self.vas_slot_of(submitting_vas) {
                self.vas_slots[vs].validations_denied =
                    self.vas_slots[vs].validations_denied.saturating_add(1);
            }
            return Err(GpuVasError::ForeignVasHandle {
                expected: submitting_vas,
                actual: handle.vas_id,
            });
        }
        let end_off = offset.checked_add(len).ok_or_else(|| {
            self.total_validations_denied = self.total_validations_denied.saturating_add(1);
            GpuVasError::AddressOverflow
        })?;
        if end_off > handle.size {
            self.total_validations_denied = self.total_validations_denied.saturating_add(1);
            if let Some(vs) = self.vas_slot_of(submitting_vas) {
                self.vas_slots[vs].validations_denied =
                    self.vas_slots[vs].validations_denied.saturating_add(1);
            }
            return Err(GpuVasError::OutOfBounds {
                gpu_va: handle.gpu_va.saturating_add(offset),
                len,
                mapping_end: handle.gpu_va.saturating_add(handle.size),
            });
        }
        let va = handle
            .gpu_va
            .checked_add(offset)
            .ok_or(GpuVasError::AddressOverflow)?;
        self.validate_va_access(submitting_vas, va, len, access)
    }

    /// Validates an entire command/pushbuffer/shader/DMA submission batch atomically against
    /// `vas_id`, returning the submitting VAS's root `pdb_phys` if every span is confined.
    pub fn validate_submission(
        &mut self,
        vas_id: GpuVasId,
        accesses: &[(u64, u64, GpuAccessKind)],
    ) -> Result<u64, GpuVasError> {
        if accesses.is_empty() {
            self.total_validations_denied = self.total_validations_denied.saturating_add(1);
            return Err(GpuVasError::EmptySubmission);
        }
        let Some(vas_slot) = self.vas_slot_of(vas_id) else {
            self.total_validations_denied = self.total_validations_denied.saturating_add(1);
            return Err(GpuVasError::UnknownVas(vas_id));
        };
        let vas = &mut self.vas_slots[vas_slot];
        let pdb = vas.pdb_phys;
        let mut ok_count = 0u64;
        let mut fail: Option<GpuVasError> = None;
        let mut cached_map: Option<&GpuVaMapping> = None;
        for &(gpu_va, len, kind) in accesses {
            let res = if let Some(m) = cached_map
                && len != 0
                && gpu_va >= m.gpu_va
                && gpu_va
                    .checked_add(len)
                    .is_some_and(|end| end <= m.gpu_va_end())
                && (!kind.is_write() || m.flags.writable)
                && (kind != GpuAccessKind::Execute || !m.flags.privileged)
            {
                Ok(m)
            } else {
                let r = Self::validate_in_vas_meta(vas, &self.map_slots, gpu_va, len, kind);
                if let Ok(m) = r {
                    cached_map = Some(m);
                }
                r
            };
            match res {
                Ok(mapping) => {
                    let aligned_off = (gpu_va - mapping.gpu_va) & !mapping.page_size.mask();
                    if aligned_off >= mapping.phys.size {
                        fail = Some(GpuVasError::OutOfBounds {
                            gpu_va,
                            len: 1,
                            mapping_end: mapping.gpu_va_end(),
                        });
                        break;
                    }
                    ok_count = ok_count.saturating_add(1);
                }
                Err(err) => {
                    fail = Some(err);
                    break;
                }
            }
        }
        if ok_count > 0 {
            vas.validations_ok = vas.validations_ok.saturating_add(ok_count);
            self.total_validations_ok = self.total_validations_ok.saturating_add(ok_count);
        }
        if let Some(err) = fail {
            vas.validations_denied = vas.validations_denied.saturating_add(1);
            self.total_validations_denied = self.total_validations_denied.saturating_add(1);
            return Err(err);
        }
        Ok(pdb)
    }

    /// Materializes every `(page_va, encoded_turing_pte)` pair for an active mapping into `out`
    /// without allocating when `out` has capacity.
    pub fn build_mapping_ptes_into(
        &self,
        vas_id: GpuVasId,
        gpu_va: u64,
        out: &mut Vec<(u64, u64)>,
    ) -> Result<(), GpuVasError> {
        let vas_slot = self
            .vas_slot_of(vas_id)
            .ok_or(GpuVasError::UnknownVas(vas_id))?;
        let vas = &self.vas_slots[vas_slot];
        let map_pos = vas
            .map_find_pos(gpu_va)
            .ok_or(GpuVasError::UnmappedAddress { vas_id, gpu_va })?;
        let node_idx = vas.sorted_nodes[map_pos];
        let mapping = self.map_slots[node_idx as usize].mapping;
        let step = mapping.page_size.bytes();
        let count = (mapping.phys.size / step) as usize;
        out.clear();
        out.reserve(count);
        for idx in 0..count {
            let off = (idx as u64) * step;
            let pte = mapping.pte_at_offset(off)?.encode()?;
            out.push((mapping.gpu_va + off, pte));
        }
        Ok(())
    }

    /// Materializes every `(page_va, encoded_turing_pte)` pair for an active mapping in `vas_id`.
    pub fn build_mapping_ptes(
        &self,
        vas_id: GpuVasId,
        gpu_va: u64,
    ) -> Result<Vec<(u64, u64)>, GpuVasError> {
        let mut out = Vec::new();
        self.build_mapping_ptes_into(vas_id, gpu_va, &mut out)?;
        Ok(out)
    }

    /// Returns the number of active physical backing leases currently tracked across all VASes.
    #[inline]
    pub fn active_phys_lease_count(&self) -> usize {
        self.active_lease_count
    }

    /// Returns the number of quarantined physical backing leases awaiting TLB invalidation.
    #[inline]
    pub fn quarantined_phys_lease_count(&self) -> usize {
        self.quarantined_lease_count
    }

    /// Populates `out` with a deterministic read-only diagnostic snapshot of all isolated
    /// client VASes, reusing `out.clients` and label string capacities with zero steady-state
    /// allocations.
    pub fn summary_into(&self, out: &mut GpuVasSummary) {
        let mut total_active_mappings = 0usize;
        let mut total_mapped_va_bytes = 0u64;
        let mut total_mapped_phys_bytes = 0u64;
        let count = self.vas_lookup.len();
        out.clients.truncate(count);
        if out.clients.capacity() < count {
            out.clients.reserve(count - out.clients.len());
        }

        for (idx, &(_, vas_slot)) in self.vas_lookup.iter().enumerate() {
            let vas = &self.vas_slots[vas_slot];
            let active_mappings = vas.sorted_vas.len();
            total_active_mappings += active_mappings;
            total_mapped_va_bytes = total_mapped_va_bytes.saturating_add(vas.mapped_va_bytes);
            total_mapped_phys_bytes = total_mapped_phys_bytes.saturating_add(vas.mapped_phys_bytes);
            if let Some(dst) = out.clients.get_mut(idx) {
                dst.vas_id = vas.id;
                dst.client_id = vas.client_id;
                dst.label.clone_from(&vas.label);
                dst.pdb_phys = vas.pdb_phys;
                dst.active_mappings = active_mappings;
                dst.mapped_va_bytes = vas.mapped_va_bytes;
                dst.mapped_phys_bytes = vas.mapped_phys_bytes;
                dst.quarantined_va_ranges = vas.quarantined_va.len();
                dst.validations_ok = vas.validations_ok;
                dst.validations_denied = vas.validations_denied;
            } else {
                out.clients.push(ClientVasSummary {
                    vas_id: vas.id,
                    client_id: vas.client_id,
                    label: vas.label.clone(),
                    pdb_phys: vas.pdb_phys,
                    active_mappings,
                    mapped_va_bytes: vas.mapped_va_bytes,
                    mapped_phys_bytes: vas.mapped_phys_bytes,
                    quarantined_va_ranges: vas.quarantined_va.len(),
                    validations_ok: vas.validations_ok,
                    validations_denied: vas.validations_denied,
                });
            }
        }

        out.active_vases = count;
        out.max_vases = self.config.max_vases;
        out.va_base = self.config.va_base;
        out.va_limit = self.config.va_limit;
        out.guard_gap = self.config.guard_gap;
        out.total_active_mappings = total_active_mappings;
        out.total_active_phys_leases = self.active_lease_count;
        out.total_quarantined_phys_leases = self.quarantined_lease_count;
        out.total_mapped_va_bytes = total_mapped_va_bytes;
        out.total_mapped_phys_bytes = total_mapped_phys_bytes;
        out.quarantined_phys_bytes = self.quarantined_phys_bytes_total;
        out.pending_tlb_tickets = self.pending_count;
        out.total_vases_created = self.total_vases_created;
        out.total_vases_destroyed = self.total_vases_destroyed;
        out.total_validations_ok = self.total_validations_ok;
        out.total_validations_denied = self.total_validations_denied;
        out.total_alias_conflicts = self.total_alias_conflicts;
        out.total_quarantine_rejections = self.total_quarantine_rejections;
    }

    /// Returns a deterministic read-only diagnostic snapshot of all isolated client VASes.
    pub fn summary(&self) -> GpuVasSummary {
        let mut out = GpuVasSummary {
            active_vases: 0,
            max_vases: self.config.max_vases,
            va_base: self.config.va_base,
            va_limit: self.config.va_limit,
            guard_gap: self.config.guard_gap,
            total_active_mappings: 0,
            total_active_phys_leases: 0,
            total_quarantined_phys_leases: 0,
            total_mapped_va_bytes: 0,
            total_mapped_phys_bytes: 0,
            quarantined_phys_bytes: 0,
            pending_tlb_tickets: 0,
            total_vases_created: 0,
            total_vases_destroyed: 0,
            total_validations_ok: 0,
            total_validations_denied: 0,
            total_alias_conflicts: 0,
            total_quarantine_rejections: 0,
            clients: Vec::with_capacity(self.vas_lookup.len()),
        };
        self.summary_into(&mut out);
        out
    }

    /// Renders a structured read-only JSON status document into caller-owned `out` without
    /// heap allocations when `out` has sufficient capacity.
    pub fn status_json_into(
        &self,
        native_compute_active: bool,
        shared_card_active: bool,
        out: &mut String,
    ) {
        let mut total_active_mappings = 0usize;
        let mut total_mapped_va_bytes = 0u64;
        let mut total_mapped_phys_bytes = 0u64;
        for &(_, vas_slot) in &self.vas_lookup {
            let vas = &self.vas_slots[vas_slot];
            total_active_mappings += vas.sorted_vas.len();
            total_mapped_va_bytes = total_mapped_va_bytes.saturating_add(vas.mapped_va_bytes);
            total_mapped_phys_bytes = total_mapped_phys_bytes.saturating_add(vas.mapped_phys_bytes);
        }
        out.clear();
        let needed = 512 + self.vas_lookup.len() * 200;
        if out.capacity() < needed {
            out.reserve(needed);
        }
        out.push_str("{\"ok\":true,\"native_compute_active\":");
        push_bool_str(out, native_compute_active);
        out.push_str(",\"shared_card_active\":");
        push_bool_str(out, shared_card_active);
        out.push_str(",\"turing_va_bits\":");
        push_u64_dec(out, u64::from(TURING_VA_BITS));
        out.push_str(",\"va_base\":\"");
        push_u64_hex_prefixed(out, self.config.va_base);
        out.push_str("\",\"va_limit\":\"");
        push_u64_hex_prefixed(out, self.config.va_limit);
        out.push_str("\",\"guard_gap_bytes\":");
        push_u64_dec(out, self.config.guard_gap);
        out.push_str(",\"active_vases\":");
        push_u64_dec(out, self.vas_lookup.len() as u64);
        out.push_str(",\"max_vases\":");
        push_u64_dec(out, self.config.max_vases as u64);
        out.push_str(",\"total_active_mappings\":");
        push_u64_dec(out, total_active_mappings as u64);
        out.push_str(",\"total_active_phys_leases\":");
        push_u64_dec(out, self.active_lease_count as u64);
        out.push_str(",\"total_quarantined_phys_leases\":");
        push_u64_dec(out, self.quarantined_lease_count as u64);
        out.push_str(",\"total_mapped_va_bytes\":");
        push_u64_dec(out, total_mapped_va_bytes);
        out.push_str(",\"total_mapped_phys_bytes\":");
        push_u64_dec(out, total_mapped_phys_bytes);
        out.push_str(",\"quarantined_phys_bytes\":");
        push_u64_dec(out, self.quarantined_phys_bytes_total);
        out.push_str(",\"pending_tlb_tickets\":");
        push_u64_dec(out, self.pending_count as u64);
        out.push_str(",\"total_vases_created\":");
        push_u64_dec(out, self.total_vases_created);
        out.push_str(",\"total_vases_destroyed\":");
        push_u64_dec(out, self.total_vases_destroyed);
        out.push_str(",\"total_validations_ok\":");
        push_u64_dec(out, self.total_validations_ok);
        out.push_str(",\"total_validations_denied\":");
        push_u64_dec(out, self.total_validations_denied);
        out.push_str(",\"total_alias_conflicts\":");
        push_u64_dec(out, self.total_alias_conflicts);
        out.push_str(",\"total_quarantine_rejections\":");
        push_u64_dec(out, self.total_quarantine_rejections);
        out.push_str(",\"vases\":[");
        for (idx, &(_, vas_slot)) in self.vas_lookup.iter().enumerate() {
            let vas = &self.vas_slots[vas_slot];
            if idx > 0 {
                out.push(',');
            }
            out.push_str("{\"vas_id\":");
            push_u64_dec(out, vas.id.0);
            out.push_str(",\"client_id\":");
            push_u64_dec(out, vas.client_id.0);
            out.push_str(",\"label\":\"");
            push_json_escaped(out, &vas.label);
            out.push_str("\",\"pdb_phys\":\"");
            push_u64_hex_prefixed(out, vas.pdb_phys);
            out.push_str("\",\"active_mappings\":");
            push_u64_dec(out, vas.sorted_vas.len() as u64);
            out.push_str(",\"mapped_va_bytes\":");
            push_u64_dec(out, vas.mapped_va_bytes);
            out.push_str(",\"mapped_phys_bytes\":");
            push_u64_dec(out, vas.mapped_phys_bytes);
            out.push_str(",\"quarantined_va_ranges\":");
            push_u64_dec(out, vas.quarantined_va.len() as u64);
            out.push_str(",\"validations_ok\":");
            push_u64_dec(out, vas.validations_ok);
            out.push_str(",\"validations_denied\":");
            push_u64_dec(out, vas.validations_denied);
            out.push('}');
        }
        out.push_str("]}\n");
    }

    /// Renders a structured read-only JSON status document for kernel diagnostics endpoints.
    pub fn status_json(&self, native_compute_active: bool, shared_card_active: bool) -> String {
        let mut out = String::with_capacity(512 + self.vas_lookup.len() * 200);
        self.status_json_into(native_compute_active, shared_card_active, &mut out);
        out
    }
}

#[inline]
fn push_bool_str(out: &mut String, v: bool) {
    out.push_str(if v { "true" } else { "false" });
}

#[inline]
fn push_u64_dec(out: &mut String, mut n: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn push_u64_hex_prefixed(out: &mut String, mut n: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 18];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = HEX[(n & 0xF) as usize];
        n >>= 4;
        if n == 0 {
            break;
        }
    }
    pos -= 1;
    buf[pos] = b'x';
    pos -= 1;
    buf[pos] = b'0';
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

#[inline]
fn align_up_checked(v: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    v.checked_add(mask).map(|x| x & !mask)
}

fn push_json_escaped(out: &mut String, input: &str) {
    for ch in input.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => {}
            c => out.push(c),
        }
    }
}
