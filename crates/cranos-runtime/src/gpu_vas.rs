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

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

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

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum LeaseState {
    Mapped,
    PendingTlbInvalidate { ticket: TlbInvalidateTicket },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PhysicalLeaseRecord {
    span: GpuPhysSpan,
    owner_vas: GpuVasId,
    owner_client: GpuClientId,
    gpu_va: u64,
    writable: bool,
    allow_shared_ro: bool,
    state: LeaseState,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum PendingTlbKind {
    Unmap { gpu_va: u64, va_bytes: u64 },
    DestroyVas { pdb_from_pool: bool, va_bytes: u64 },
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct PendingTlbOp {
    ticket: TlbInvalidateTicket,
    vas_id: GpuVasId,
    pdb_phys: u64,
    kind: PendingTlbKind,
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
    mappings: BTreeMap<u64, GpuVaMapping>,
    quarantined_va: Vec<(TlbInvalidateTicket, u64, u64)>,
    mapped_va_bytes: u64,
    mapped_phys_bytes: u64,
    validations_ok: u64,
    validations_denied: u64,
}

impl ClientVas {
    fn occupied_va_intervals(&self) -> Vec<(u64, u64)> {
        let mut out = Vec::with_capacity(self.mappings.len() + self.quarantined_va.len());
        for m in self.mappings.values() {
            out.push((m.gpu_va, m.gpu_va_end()));
        }
        for &(_, start, size) in &self.quarantined_va {
            out.push((start, start + size));
        }
        out.sort_unstable_by_key(|&(s, _)| s);
        out
    }

    fn va_overlaps_any(&self, start: u64, end: u64) -> bool {
        if let Some((_, prev)) = self.mappings.range(..=start).next_back()
            && prev.gpu_va_end() > start
        {
            return true;
        }
        if let Some((&next_start, _)) = self.mappings.range(start..).next()
            && next_start < end
        {
            return true;
        }
        for &(_, q_start, q_size) in &self.quarantined_va {
            if q_start < end && start < q_start + q_size {
                return true;
            }
        }
        false
    }

    fn alloc_va_range(
        &self,
        va_base: u64,
        va_limit: u64,
        guard_gap: u64,
        size: u64,
        align: u64,
    ) -> Result<u64, GpuVasError> {
        let mut intervals = self.occupied_va_intervals();
        // Reserve the GSP PDE window if it falls inside [va_base .. va_limit).
        let res_start = GPU_VA_RESERVED_PDES;
        let res_end = GPU_VA_RESERVED_PDES + GPU_VA_RESERVED_SIZE;
        if res_start < va_limit && res_end > va_base {
            intervals.push((res_start, res_end));
            intervals.sort_unstable_by_key(|&(s, _)| s);
        }

        let mut cand = align_up_checked(va_base, align).ok_or(GpuVasError::AddressOverflow)?;
        for (occ_start, occ_end) in intervals {
            let need_end = cand
                .checked_add(size)
                .and_then(|e| e.checked_add(guard_gap))
                .ok_or(GpuVasError::VaSpaceExhausted { vas_id: self.id })?;
            if need_end <= occ_start {
                return Ok(cand);
            }
            let min_after = occ_end
                .checked_add(guard_gap)
                .ok_or(GpuVasError::VaSpaceExhausted { vas_id: self.id })?;
            if cand < min_after {
                cand = align_up_checked(min_after, align)
                    .ok_or(GpuVasError::VaSpaceExhausted { vas_id: self.id })?;
            }
        }

        let cand_end = cand
            .checked_add(size)
            .ok_or(GpuVasError::VaSpaceExhausted { vas_id: self.id })?;
        if cand_end <= va_limit {
            Ok(cand)
        } else {
            Err(GpuVasError::VaSpaceExhausted { vas_id: self.id })
        }
    }
}

/// Manages isolated per-client GPU Virtual Address Spaces, physical VRAM/sysmem confinement,
/// two-phase TLB-invalidation fencing, and fail-closed GPU VA submission validation.
pub struct GpuVasManager {
    config: GpuVasConfig,
    pdb_pool: Option<PdbPool>,
    next_vas_id: u64,
    next_ticket_id: u64,
    vases: BTreeMap<GpuVasId, ClientVas>,
    leases: Vec<PhysicalLeaseRecord>,
    pending_tlb: BTreeMap<TlbInvalidateTicket, PendingTlbOp>,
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
            vases: BTreeMap::new(),
            leases: Vec::new(),
            pending_tlb: BTreeMap::new(),
            total_vases_created: 0,
            total_vases_destroyed: 0,
            total_validations_ok: 0,
            total_validations_denied: 0,
            total_alias_conflicts: 0,
            total_quarantine_rejections: 0,
        })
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
        if self.vases.len() >= self.config.max_vases {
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
        if self.vases.len() >= self.config.max_vases {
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
        let pdb_in_use = self.vases.values().any(|v| v.pdb_phys == pdb_phys)
            || self.pending_tlb.values().any(|op| op.pdb_phys == pdb_phys);
        if pdb_in_use {
            return Err(GpuVasError::DuplicatePdb(pdb_phys));
        }

        let vas_id = GpuVasId(self.next_vas_id);
        self.next_vas_id = self.next_vas_id.saturating_add(1);
        self.vases.insert(
            vas_id,
            ClientVas {
                id: vas_id,
                client_id,
                label,
                pdb_phys,
                pdb_from_pool,
                mappings: BTreeMap::new(),
                quarantined_va: Vec::new(),
                mapped_va_bytes: 0,
                mapped_phys_bytes: 0,
                validations_ok: 0,
                validations_denied: 0,
            },
        );
        self.total_vases_created = self.total_vases_created.saturating_add(1);
        Ok(vas_id)
    }

    /// Returns the distinct root PDB physical address of an active VAS.
    pub fn pdb_phys(&self, vas_id: GpuVasId) -> Result<u64, GpuVasError> {
        self.vases
            .get(&vas_id)
            .map(|v| v.pdb_phys)
            .ok_or(GpuVasError::UnknownVas(vas_id))
    }

    /// Allocates a non-overlapping aligned GPU VA range with guard gaps in `req.vas_id` and maps
    /// `req.phys` into it after checking physical confinement across all clients.
    pub fn map_auto(&mut self, req: &GpuMapRequest) -> Result<GpuVasHandle, GpuVasError> {
        self.validate_map_request(req)?;
        let align = req.page_size.bytes();
        let gpu_va = {
            let vas = self
                .vases
                .get(&req.vas_id)
                .ok_or(GpuVasError::UnknownVas(req.vas_id))?;
            if vas.mappings.len() >= self.config.max_mappings_per_vas {
                return Err(GpuVasError::MaxMappingsReached {
                    vas_id: req.vas_id,
                    limit: self.config.max_mappings_per_vas,
                });
            }
            vas.alloc_va_range(
                self.config.va_base,
                self.config.va_limit,
                self.config.guard_gap,
                req.phys.size,
                align,
            )?
        };
        self.check_physical_confinement(req)?;
        self.insert_mapping(gpu_va, req)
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
        {
            let vas = self
                .vases
                .get(&req.vas_id)
                .ok_or(GpuVasError::UnknownVas(req.vas_id))?;
            if vas.mappings.len() >= self.config.max_mappings_per_vas {
                return Err(GpuVasError::MaxMappingsReached {
                    vas_id: req.vas_id,
                    limit: self.config.max_mappings_per_vas,
                });
            }
            if vas.va_overlaps_any(gpu_va, end) {
                return Err(GpuVasError::VaOverlap { gpu_va });
            }
        }
        self.check_physical_confinement(req)?;
        self.insert_mapping(gpu_va, req)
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
        for rec in &self.leases {
            if !rec.span.overlaps(req.phys) {
                continue;
            }
            match rec.state {
                LeaseState::PendingTlbInvalidate { ticket } => {
                    self.total_quarantine_rejections =
                        self.total_quarantine_rejections.saturating_add(1);
                    return Err(GpuVasError::PhysicalRangeQuarantined { ticket });
                }
                LeaseState::Mapped => {
                    let shared_ro_allowed = !rec.writable
                        && !req.flags.writable
                        && rec.allow_shared_ro
                        && req.allow_shared_ro;
                    if !shared_ro_allowed {
                        self.total_alias_conflicts = self.total_alias_conflicts.saturating_add(1);
                        return Err(GpuVasError::PhysicalAliasConflict {
                            existing_vas: rec.owner_vas,
                        });
                    }
                }
            }
        }
        Ok(())
    }

    fn insert_mapping(
        &mut self,
        gpu_va: u64,
        req: &GpuMapRequest,
    ) -> Result<GpuVasHandle, GpuVasError> {
        let vas = self
            .vases
            .get_mut(&req.vas_id)
            .ok_or(GpuVasError::UnknownVas(req.vas_id))?;
        let client_id = vas.client_id;
        let mapping = GpuVaMapping {
            gpu_va,
            phys: req.phys,
            page_size: req.page_size,
            flags: req.flags,
            allow_shared_ro: req.allow_shared_ro,
        };
        vas.mappings.insert(gpu_va, mapping);
        vas.mapped_va_bytes = vas.mapped_va_bytes.saturating_add(req.phys.size);
        vas.mapped_phys_bytes = vas.mapped_phys_bytes.saturating_add(req.phys.size);

        self.leases.push(PhysicalLeaseRecord {
            span: req.phys,
            owner_vas: req.vas_id,
            owner_client: client_id,
            gpu_va,
            writable: req.flags.writable,
            allow_shared_ro: req.allow_shared_ro,
            state: LeaseState::Mapped,
        });

        Ok(GpuVasHandle {
            vas_id: req.vas_id,
            gpu_va,
            size: req.phys.size,
        })
    }

    /// Phase 1 of two-phase unmap: immediately removes `gpu_va` from `vas_id` so subsequent GPU
    /// submissions fail closed, while quarantining both the VA slot and backing physical pages
    /// until [`Self::confirm_tlb_invalidate`] acknowledges the hardware TLB flush.
    pub fn begin_unmap(
        &mut self,
        vas_id: GpuVasId,
        gpu_va: u64,
    ) -> Result<TlbInvalidateTicket, GpuVasError> {
        let (pdb_phys, mapping) = {
            let vas = self
                .vases
                .get_mut(&vas_id)
                .ok_or(GpuVasError::UnknownVas(vas_id))?;
            let mapping = vas
                .mappings
                .remove(&gpu_va)
                .ok_or(GpuVasError::UnmappedAddress { vas_id, gpu_va })?;
            vas.mapped_va_bytes = vas.mapped_va_bytes.saturating_sub(mapping.phys.size);
            vas.mapped_phys_bytes = vas.mapped_phys_bytes.saturating_sub(mapping.phys.size);
            (vas.pdb_phys, mapping)
        };

        let ticket = TlbInvalidateTicket(self.next_ticket_id);
        self.next_ticket_id = self.next_ticket_id.saturating_add(1);

        if let Some(vas) = self.vases.get_mut(&vas_id) {
            vas.quarantined_va.push((ticket, gpu_va, mapping.phys.size));
        }
        for rec in &mut self.leases {
            if rec.owner_vas == vas_id && rec.gpu_va == gpu_va && rec.state == LeaseState::Mapped {
                rec.state = LeaseState::PendingTlbInvalidate { ticket };
            }
        }
        self.pending_tlb.insert(
            ticket,
            PendingTlbOp {
                ticket,
                vas_id,
                pdb_phys,
                kind: PendingTlbKind::Unmap {
                    gpu_va,
                    va_bytes: mapping.phys.size,
                },
            },
        );
        Ok(ticket)
    }

    /// Phase 1 of asynchronous two-phase VAS teardown: removes `vas_id` from active execution
    /// immediately and quarantines all remaining physical spans and the root PDB until hardware
    /// TLB invalidation confirms `ticket`.
    pub fn begin_destroy_vas(
        &mut self,
        vas_id: GpuVasId,
    ) -> Result<TlbInvalidateTicket, GpuVasError> {
        let vas = self
            .vases
            .remove(&vas_id)
            .ok_or(GpuVasError::UnknownVas(vas_id))?;
        let ticket = TlbInvalidateTicket(self.next_ticket_id);
        self.next_ticket_id = self.next_ticket_id.saturating_add(1);

        let mut va_bytes = vas.mapped_va_bytes;
        for &(_, _, q_sz) in &vas.quarantined_va {
            va_bytes = va_bytes.saturating_add(q_sz);
        }

        // Supersede any earlier single-mapping pending tickets for this VAS under the full-PDB flush.
        let old_tickets: Vec<TlbInvalidateTicket> = self
            .pending_tlb
            .values()
            .filter(|op| op.vas_id == vas_id)
            .map(|op| op.ticket)
            .collect();
        for old in old_tickets {
            self.pending_tlb.remove(&old);
        }

        for rec in &mut self.leases {
            if rec.owner_vas == vas_id {
                rec.state = LeaseState::PendingTlbInvalidate { ticket };
            }
        }
        self.pending_tlb.insert(
            ticket,
            PendingTlbOp {
                ticket,
                vas_id,
                pdb_phys: vas.pdb_phys,
                kind: PendingTlbKind::DestroyVas {
                    pdb_from_pool: vas.pdb_from_pool,
                    va_bytes,
                },
            },
        );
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
            .pending_tlb
            .remove(&ticket)
            .ok_or(GpuVasError::UnknownTlbTicket(ticket))?;

        let mut reclaimed_entries = 0usize;
        let mut reclaimed_phys_bytes = 0u64;
        self.leases.retain(|rec| {
            if rec.state == (LeaseState::PendingTlbInvalidate { ticket }) {
                reclaimed_entries += 1;
                reclaimed_phys_bytes = reclaimed_phys_bytes.saturating_add(rec.span.size);
                false
            } else {
                true
            }
        });

        let (reclaimed_va_bytes, reclaimed_pdb) = match op.kind {
            PendingTlbKind::Unmap { va_bytes, .. } => {
                if let Some(vas) = self.vases.get_mut(&op.vas_id) {
                    vas.quarantined_va.retain(|&(t, _, _)| t != ticket);
                }
                (va_bytes, false)
            }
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
        let vas = self
            .vases
            .remove(&vas_id)
            .ok_or(GpuVasError::UnknownVas(vas_id))?;

        let reclaimed_mappings = vas.mappings.len();
        let mut reclaimed_va_bytes = vas.mapped_va_bytes;
        for &(_, _, q_sz) in &vas.quarantined_va {
            reclaimed_va_bytes = reclaimed_va_bytes.saturating_add(q_sz);
        }

        let mut reclaimed_phys_bytes = 0u64;
        self.leases.retain(|rec| {
            if rec.owner_vas == vas_id {
                reclaimed_phys_bytes = reclaimed_phys_bytes.saturating_add(rec.span.size);
                false
            } else {
                true
            }
        });

        let pending_keys: Vec<TlbInvalidateTicket> = self
            .pending_tlb
            .values()
            .filter(|op| op.vas_id == vas_id)
            .map(|op| op.ticket)
            .collect();
        let reclaimed_pending_tickets = pending_keys.len();
        for key in pending_keys {
            self.pending_tlb.remove(&key);
        }

        if vas.pdb_from_pool
            && let Some(pool) = self.pdb_pool.as_mut()
        {
            pool.free(vas.pdb_phys);
        }
        self.total_vases_destroyed = self.total_vases_destroyed.saturating_add(1);

        Ok(VasTeardownReport {
            vas_id,
            client_id: vas.client_id,
            pdb_phys: vas.pdb_phys,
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
        let Some(vas) = self.vases.get_mut(&vas_id) else {
            self.total_validations_denied = self.total_validations_denied.saturating_add(1);
            return Err(GpuVasError::UnknownVas(vas_id));
        };

        let result = Self::validate_in_vas(vas, gpu_va, len, access);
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

    fn validate_in_vas(
        vas: &ClientVas,
        gpu_va: u64,
        len: u64,
        access: GpuAccessKind,
    ) -> Result<ValidatedGpuAccess, GpuVasError> {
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

        let Some((_, mapping)) = vas.mappings.range(..=gpu_va).next_back() else {
            return Err(GpuVasError::UnmappedAddress {
                vas_id: vas.id,
                gpu_va,
            });
        };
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
            if let Some(vas) = self.vases.get_mut(&submitting_vas) {
                vas.validations_denied = vas.validations_denied.saturating_add(1);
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
            if let Some(vas) = self.vases.get_mut(&submitting_vas) {
                vas.validations_denied = vas.validations_denied.saturating_add(1);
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
        let mut pdb = 0u64;
        for &(gpu_va, len, kind) in accesses {
            let valid = self.validate_va_access(vas_id, gpu_va, len, kind)?;
            pdb = valid.pdb_phys;
        }
        Ok(pdb)
    }

    /// Materializes every `(page_va, encoded_turing_pte)` pair for an active mapping in `vas_id`.
    pub fn build_mapping_ptes(
        &self,
        vas_id: GpuVasId,
        gpu_va: u64,
    ) -> Result<Vec<(u64, u64)>, GpuVasError> {
        let vas = self
            .vases
            .get(&vas_id)
            .ok_or(GpuVasError::UnknownVas(vas_id))?;
        let mapping = vas
            .mappings
            .get(&gpu_va)
            .ok_or(GpuVasError::UnmappedAddress { vas_id, gpu_va })?;
        let step = mapping.page_size.bytes();
        let count = (mapping.phys.size / step) as usize;
        let mut out = Vec::with_capacity(count);
        for idx in 0..count {
            let off = (idx as u64) * step;
            let pte = mapping.pte_at_offset(off)?.encode()?;
            out.push((mapping.gpu_va + off, pte));
        }
        Ok(out)
    }

    /// Returns the number of active physical backing leases currently tracked across all VASes.
    pub fn active_phys_lease_count(&self) -> usize {
        self.leases
            .iter()
            .filter(|r| r.state == LeaseState::Mapped)
            .count()
    }

    /// Returns the number of quarantined physical backing leases awaiting TLB invalidation.
    pub fn quarantined_phys_lease_count(&self) -> usize {
        self.leases
            .iter()
            .filter(|r| matches!(r.state, LeaseState::PendingTlbInvalidate { .. }))
            .count()
    }

    /// Returns a deterministic read-only diagnostic snapshot of all isolated client VASes.
    pub fn summary(&self) -> GpuVasSummary {
        let mut total_active_mappings = 0usize;
        let mut total_mapped_va_bytes = 0u64;
        let mut total_mapped_phys_bytes = 0u64;
        let mut clients = Vec::with_capacity(self.vases.len());

        for vas in self.vases.values() {
            total_active_mappings += vas.mappings.len();
            total_mapped_va_bytes = total_mapped_va_bytes.saturating_add(vas.mapped_va_bytes);
            total_mapped_phys_bytes = total_mapped_phys_bytes.saturating_add(vas.mapped_phys_bytes);
            clients.push(ClientVasSummary {
                vas_id: vas.id,
                client_id: vas.client_id,
                label: vas.label.clone(),
                pdb_phys: vas.pdb_phys,
                active_mappings: vas.mappings.len(),
                mapped_va_bytes: vas.mapped_va_bytes,
                mapped_phys_bytes: vas.mapped_phys_bytes,
                quarantined_va_ranges: vas.quarantined_va.len(),
                validations_ok: vas.validations_ok,
                validations_denied: vas.validations_denied,
            });
        }

        let mut total_active_phys_leases = 0usize;
        let mut total_quarantined_phys_leases = 0usize;
        let mut quarantined_phys_bytes = 0u64;
        for rec in &self.leases {
            match rec.state {
                LeaseState::Mapped => total_active_phys_leases += 1,
                LeaseState::PendingTlbInvalidate { .. } => {
                    total_quarantined_phys_leases += 1;
                    quarantined_phys_bytes = quarantined_phys_bytes.saturating_add(rec.span.size);
                }
            }
        }

        GpuVasSummary {
            active_vases: self.vases.len(),
            max_vases: self.config.max_vases,
            va_base: self.config.va_base,
            va_limit: self.config.va_limit,
            guard_gap: self.config.guard_gap,
            total_active_mappings,
            total_active_phys_leases,
            total_quarantined_phys_leases,
            total_mapped_va_bytes,
            total_mapped_phys_bytes,
            quarantined_phys_bytes,
            pending_tlb_tickets: self.pending_tlb.len(),
            total_vases_created: self.total_vases_created,
            total_vases_destroyed: self.total_vases_destroyed,
            total_validations_ok: self.total_validations_ok,
            total_validations_denied: self.total_validations_denied,
            total_alias_conflicts: self.total_alias_conflicts,
            total_quarantine_rejections: self.total_quarantine_rejections,
            clients,
        }
    }

    /// Renders a structured read-only JSON status document for kernel diagnostics endpoints.
    pub fn status_json(&self, native_compute_active: bool, shared_card_active: bool) -> String {
        let s = self.summary();
        let mut out = format!(
            "{{\"ok\":true,\"native_compute_active\":{},\"shared_card_active\":{},\"turing_va_bits\":{},\"va_base\":\"{:#x}\",\"va_limit\":\"{:#x}\",\"guard_gap_bytes\":{},\"active_vases\":{},\"max_vases\":{},\"total_active_mappings\":{},\"total_active_phys_leases\":{},\"total_quarantined_phys_leases\":{},\"total_mapped_va_bytes\":{},\"total_mapped_phys_bytes\":{},\"quarantined_phys_bytes\":{},\"pending_tlb_tickets\":{},\"total_vases_created\":{},\"total_vases_destroyed\":{},\"total_validations_ok\":{},\"total_validations_denied\":{},\"total_alias_conflicts\":{},\"total_quarantine_rejections\":{},\"vases\":[",
            native_compute_active,
            shared_card_active,
            TURING_VA_BITS,
            s.va_base,
            s.va_limit,
            s.guard_gap,
            s.active_vases,
            s.max_vases,
            s.total_active_mappings,
            s.total_active_phys_leases,
            s.total_quarantined_phys_leases,
            s.total_mapped_va_bytes,
            s.total_mapped_phys_bytes,
            s.quarantined_phys_bytes,
            s.pending_tlb_tickets,
            s.total_vases_created,
            s.total_vases_destroyed,
            s.total_validations_ok,
            s.total_validations_denied,
            s.total_alias_conflicts,
            s.total_quarantine_rejections,
        );
        for (idx, c) in s.clients.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push_str(&format!(
                "{{\"vas_id\":{},\"client_id\":{},\"label\":\"{}\",\"pdb_phys\":\"{:#x}\",\"active_mappings\":{},\"mapped_va_bytes\":{},\"mapped_phys_bytes\":{},\"quarantined_va_ranges\":{},\"validations_ok\":{},\"validations_denied\":{}}}",
                c.vas_id.0,
                c.client_id.0,
                json_escape_simple(&c.label),
                c.pdb_phys,
                c.active_mappings,
                c.mapped_va_bytes,
                c.mapped_phys_bytes,
                c.quarantined_va_ranges,
                c.validations_ok,
                c.validations_denied,
            ));
        }
        out.push_str("]}\n");
        out
    }
}

#[inline]
fn align_up_checked(v: u64, align: u64) -> Option<u64> {
    debug_assert!(align.is_power_of_two());
    let mask = align - 1;
    v.checked_add(mask).map(|x| x & !mask)
}

fn json_escape_simple(input: &str) -> String {
    let mut out = String::with_capacity(input.len());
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
    out
}
