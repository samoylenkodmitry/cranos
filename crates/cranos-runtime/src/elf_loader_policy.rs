//! Hardened Ring-3 ELF binary admission (`W^X`, NX-stack, RELRO/BIND_NOW, ELF-bomb defense),
//! guard-page enforcement, and hardware-entropy ASLR virtual-address layout planner.
//!
//! Validates x86-64 Ring-3 ELF image descriptors fail-closed before allocating a single page:
//! - Enforces strict `W^X` (`PF_W && PF_X` denied), non-executable stacks, null-page guard
//!   (`vaddr >= 0x10000`), canonical user-half ceiling (`end <= 0x0000_7FFF_FFFF_0000`),
//!   `filesz <= memsz`, valid page alignment, zero overlapping `PT_LOAD` segments,
//!   per-tier total `memsz` quotas (ELF-bomb defense), no foreign `PT_INTERP`, and mandatory
//!   PIE + `PT_GNU_RELRO` + `BIND_NOW` for untrusted/service tiers,
//! - Places PIE code/data, x86-64 SysV Variant II `PT_TLS` + negative `%fs:` TCB offset,
//!   heap arena, `mmap` arena, and downward-growing user stack inside disjoint canonical
//!   user-space bands with unmapped guard pages on BOTH sides of every region,
//! - Allocates strictly zero heap bytes on [`validate_and_plan_into`] / [`plan_ring3_layout_into`],
//! - Persists loader policy via the deterministic CRC32-authenticated `CRNELF01` codec with
//!   fail-closed fallback (`decode_or_default`) and built-in deterministic `run_selftest()`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::ops::{BitAnd, BitOr};

use crate::block_volume::crc32_ieee;
use crate::openai_sse::push_u64_dec;

/// Binary magic header for persisted ELF loader policy blobs.
pub const POLICY_CODEC_MAGIC: [u8; 8] = *b"CRNELF01";
/// Binary schema version for persisted ELF loader policy blobs.
pub const POLICY_CODEC_VERSION: u16 = 1;
/// Exact encoded wire length in bytes of a `CRNELF01` policy payload.
pub const POLICY_WIRE_LEN: usize = 34;
/// Architectural x86-64 virtual memory page size in bytes.
pub const PAGE_SIZE: u64 = 4096;
/// Minimum permitted user-space virtual address (blocks null-page and low-64KiB mappings).
pub const MIN_USER_VADDR: u64 = 0x0000_0000_0001_0000;
/// Maximum canonical x86-64 Ring-3 user-half virtual address (exclusive).
pub const MAX_USER_VADDR: u64 = 0x0000_7FFF_FFFF_0000;
/// Lower bound for ASLR placement inside canonical user space.
pub const ASLR_MIN_BASE: u64 = 0x0000_0000_1000_0000;
/// Upper bound for ASLR placement inside canonical user space.
pub const ASLR_MAX_TOP: u64 = 0x0000_7FFF_0000_0000;
/// Maximum `PT_LOAD` segments supported in a single Ring-3 image.
pub const MAX_LOAD_SEGMENTS: usize = 16;
/// Maximum configurable guard page count per boundary.
pub const MAX_STACK_GUARD_PAGES: u16 = 64;
/// Maximum configurable per-tier `memsz` ceiling in MiB (4 GiB).
pub const MAX_TIER_MEMSZ_MIB: u32 = 4_096;
/// Default user stack reservation size in bytes (2 MiB).
pub const DEFAULT_STACK_SIZE_BYTES: u64 = 2 * 1024 * 1024;
/// Default initial heap arena reservation size in bytes (16 MiB).
pub const DEFAULT_HEAP_ARENA_BYTES: u64 = 16 * 1024 * 1024;
/// Default `mmap` arena reservation size in bytes (64 MiB).
pub const DEFAULT_MMAP_ARENA_BYTES: u64 = 64 * 1024 * 1024;
/// x86-64 SysV Variant II Thread Control Block header size at `%fs:0` in bytes.
pub const TCB_HEADER_BYTES: u64 = 64;
/// Maximum permitted single `PT_TLS` block size (16 MiB).
pub const MAX_TLS_BYTES: u64 = 16 * 1024 * 1024;
/// Number of distinct [`BinaryTrustTier`] categories.
pub const TRUST_TIER_COUNT: usize = 4;
/// Worst-case number of [`MappedRegion`] entries emitted by [`validate_and_plan_into`]:
/// `MAX_LOAD_SEGMENTS` + 2 image guards + TLS (+ 2 guards) + heap (+ 2 guards) + mmap (+ 2 guards)
/// + stack (+ 2 guards).
pub const MAX_PLANNED_REGIONS: usize = MAX_LOAD_SEGMENTS + 14;

const FLAG_REQUIRE_WX_STRICT: u16 = 1 << 0;
const FLAG_REQUIRE_PIE_UNTRUSTED: u16 = 1 << 1;
const FLAG_REQUIRE_RELRO_BIND_NOW: u16 = 1 << 2;
const FLAG_REQUIRE_ASLR_ENTROPY: u16 = 1 << 3;
const ALL_POLICY_FLAGS: u16 = FLAG_REQUIRE_WX_STRICT
    | FLAG_REQUIRE_PIE_UNTRUSTED
    | FLAG_REQUIRE_RELRO_BIND_NOW
    | FLAG_REQUIRE_ASLR_ENTROPY;

const BAND_PIE_START: u64 = 0x0000_0001_0000_0000;
const BAND_PIE_SLIDE_PAGES: u64 = 0x0010_0000; // 4 GiB entropy window (20 bits)
const BAND_TLS_START: u64 = 0x0000_2100_0000_0000;
const BAND_TLS_SLIDE_PAGES: u64 = 0x0010_0000;
const BAND_HEAP_START: u64 = 0x0000_3100_0000_0000;
const BAND_HEAP_SLIDE_PAGES: u64 = 0x0010_0000;
const BAND_MMAP_START: u64 = 0x0000_5100_0000_0000;
const BAND_MMAP_SLIDE_PAGES: u64 = 0x0010_0000;
const BAND_STACK_START: u64 = 0x0000_7100_0000_0000;
const BAND_STACK_SLIDE_PAGES: u64 = 0x0010_0000;

/// Trust classification of a Ring-3 ELF executable determining quotas and hardening rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
#[repr(u8)]
pub enum BinaryTrustTier {
    /// Core Ring-3 isolated CranOS system service.
    SystemService = 0,
    /// Track F native Rust compiler / linker / differential-test binary.
    NativeToolchainBinary = 1,
    /// Owner-installed native Cranpose application.
    OwnerInstalledApp = 2,
    /// Untrusted or LLM-generated Ring-3 application.
    GeneratedLlmApp = 3,
}

impl BinaryTrustTier {
    /// All trust tiers in canonical policy order.
    pub const ALL: [Self; TRUST_TIER_COUNT] = [
        Self::SystemService,
        Self::NativeToolchainBinary,
        Self::OwnerInstalledApp,
        Self::GeneratedLlmApp,
    ];
}

/// ELF object file type (`e_type`) supported for Ring-3 loading.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ElfObjectType {
    /// Non-PIE static executable (`ET_EXEC`).
    EtExec = 2,
    /// Position-Independent Executable (`ET_DYN`).
    EtDyn = 3,
}

/// Validated page permission flags for a `PT_LOAD` segment or planned virtual region.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq, Hash)]
pub struct SegmentFlags(u8);

impl SegmentFlags {
    /// Unmapped / no-access permissions (used for guard pages).
    pub const NONE: Self = Self(0);
    /// Readable (`PF_R`).
    pub const READ: Self = Self(1 << 0);
    /// Writable (`PF_W`).
    pub const WRITE: Self = Self(1 << 1);
    /// Executable (`PF_X`).
    pub const EXEC: Self = Self(1 << 2);
    /// All defined segment flag bits.
    pub const ALL: Self = Self(0x07);

    /// Converts standard ELF `p_flags` (`PF_X=1, PF_W=2, PF_R=4`) into [`SegmentFlags`].
    pub const fn from_elf_p_flags(p_flags: u32) -> Self {
        let mut bits = 0u8;
        if (p_flags & 0x4) != 0 {
            bits |= Self::READ.0;
        }
        if (p_flags & 0x2) != 0 {
            bits |= Self::WRITE.0;
        }
        if (p_flags & 0x1) != 0 {
            bits |= Self::EXEC.0;
        }
        Self(bits)
    }

    /// Returns the raw permission bits.
    pub const fn bits(self) -> u8 {
        self.0
    }

    /// Returns `true` if `self` contains every bit in `other`.
    pub const fn contains(self, other: Self) -> bool {
        (self.0 & other.0) == other.0
    }

    /// Returns `true` if both `WRITE` and `EXEC` are set (a `W^X` violation).
    pub const fn is_writable_and_executable(self) -> bool {
        self.contains(Self::WRITE) && self.contains(Self::EXEC)
    }
}

impl BitOr for SegmentFlags {
    type Output = Self;

    fn bitor(self, rhs: Self) -> Self::Output {
        Self(self.0 | rhs.0)
    }
}

impl BitAnd for SegmentFlags {
    type Output = Self;

    fn bitand(self, rhs: Self) -> Self::Output {
        Self(self.0 & rhs.0)
    }
}

/// Parsed `PT_LOAD` segment metadata inspected prior to page allocation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElfSegmentSpec {
    /// Virtual address (`p_vaddr`) — absolute for `ET_EXEC`, image-relative for `ET_DYN`.
    pub vaddr: u64,
    /// File offset (`p_offset`).
    pub offset: u64,
    /// Initialized file byte count (`p_filesz`).
    pub filesz: u64,
    /// Virtual memory span in bytes (`p_memsz`).
    pub memsz: u64,
    /// Segment alignment (`p_align`, power of two in `PAGE_SIZE..=2 MiB`).
    pub align: u64,
    /// Segment memory permissions (`PF_R` / `PF_W` / `PF_X`).
    pub flags: SegmentFlags,
}

/// Parsed `PT_TLS` thread-local storage template specification.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TlsSegmentSpec {
    /// Initialized TLS template bytes (`p_filesz`).
    pub filesz: u64,
    /// Total TLS memory bytes including TBSS (`p_memsz`).
    pub memsz: u64,
    /// Power-of-two TLS alignment (`1..=PAGE_SIZE`).
    pub align: u64,
}

/// Complete Ring-3 ELF image admission descriptor passed by slice with zero allocations.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElfImageSpec<'a> {
    /// ELF object type (`ET_EXEC` or `ET_DYN` PIE).
    pub object_type: ElfObjectType,
    /// Entry-point virtual address (absolute for `ET_EXEC`, relative for `ET_DYN`).
    pub entry_vaddr: u64,
    /// `PT_LOAD` segments to validate and map.
    pub segments: &'a [ElfSegmentSpec],
    /// Optional `PT_TLS` template segment.
    pub tls: Option<TlsSegmentSpec>,
    /// `true` if `PT_GNU_STACK` requested executable stack permissions.
    pub has_exec_stack: bool,
    /// `true` if `PT_GNU_RELRO` is present.
    pub has_gnu_relro: bool,
    /// `true` if `DF_BIND_NOW` / `DF_1_NOW` eager relocation binding is set.
    pub has_bind_now: bool,
    /// `true` if the binary declares an external `PT_INTERP` dynamic linker path.
    pub has_foreign_interp: bool,
    /// Requested user stack size in bytes (`0` selects [`DEFAULT_STACK_SIZE_BYTES`]).
    pub stack_bytes: u64,
    /// Requested heap arena size in bytes (`0` selects [`DEFAULT_HEAP_ARENA_BYTES`]).
    pub heap_bytes: u64,
    /// Requested `mmap` arena size in bytes (`0` selects [`DEFAULT_MMAP_ARENA_BYTES`]).
    pub mmap_bytes: u64,
}

/// ASLR entropy mode controlling Ring-3 layout randomization.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum AslrMode {
    /// Hardware-sourced 64-bit ASLR entropy seed (degenerate values rejected fail-closed).
    HardwareEntropy {
        /// Hardware CSPRNG/RDRAND entropy word.
        entropy_u64: u64,
    },
    /// Deterministic zero-slide mode permitted ONLY for Track F `NativeToolchainBinary`
    /// differential testing harnesses.
    DisabledForDifferentialTest,
}

/// Functional kind of a virtual memory region emitted in an [`AslrLayoutPlan`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum RegionKind {
    /// Mapped `PT_LOAD` code/rodata/data segment.
    LoadSegment {
        /// Original index inside `ElfImageSpec::segments`.
        segment_index: u8,
    },
    /// Mapped x86-64 SysV Variant II `PT_TLS` + TCB region.
    TlsBlock,
    /// Mapped writable non-executable heap arena.
    HeapArena,
    /// Mapped writable non-executable `mmap` arena.
    MmapArena,
    /// Mapped downward-growing non-executable user stack.
    UserStack,
    /// Unmapped no-access guard region (`SegmentFlags::NONE`) bounding code, TLS, heap,
    /// mmap, or stack.
    GuardPage,
}

/// Page-aligned virtual address range emitted by [`validate_and_plan_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MappedRegion {
    /// Inclusive page-aligned start virtual address.
    pub start: u64,
    /// Exclusive page-aligned end virtual address (`start < end`).
    pub end: u64,
    /// Effective page permissions (`SegmentFlags::NONE` for [`RegionKind::GuardPage`]).
    pub flags: SegmentFlags,
    /// Region role inside the Ring-3 address space.
    pub kind: RegionKind,
}

impl MappedRegion {
    /// Returns the region length in bytes (`end - start`).
    pub const fn len(self) -> u64 {
        self.end - self.start
    }

    /// Returns `true` if `self` has zero length (always `false` for valid planned regions).
    pub const fn is_empty(self) -> bool {
        self.start >= self.end
    }

    /// Returns `true` if `self` and `other` share any virtual address.
    pub const fn overlaps(self, other: Self) -> bool {
        self.start < other.end && other.start < self.end
    }
}

/// Deterministic Ring-3 virtual memory layout computed by [`validate_and_plan_into`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AslrLayoutPlan {
    /// Relocated PIE load bias (`0` for `ET_EXEC`).
    pub load_bias: u64,
    /// Relocated virtual entry point (`entry_vaddr + load_bias`).
    pub entry_point: u64,
    /// Relocated image base virtual address (first mapped `PT_LOAD` page).
    pub image_base: u64,
    /// Exclusive end of mapped `PT_LOAD` image pages.
    pub image_end: u64,
    /// Optional `%fs:0` TCB base address when `PT_TLS` is present.
    pub tcb_fs_base: Option<u64>,
    /// Optional negative `%fs:` byte offset (`-(aligned_tls_size as i64)`) to TLS data start.
    pub tls_tcb_neg_offset: Option<i64>,
    /// Start of mapped heap arena.
    pub heap_base: u64,
    /// Start of mapped `mmap` arena.
    pub mmap_base: u64,
    /// Bottom (lowest mapped address) of user stack.
    pub stack_bottom: u64,
    /// Top (exclusive upper bound) of user stack.
    pub stack_top: u64,
    /// 16-byte aligned initial user `%rsp` below `stack_top`.
    pub initial_rsp: u64,
    /// Total mapped image + TLS bytes validated against tier quota.
    pub total_image_bytes: u64,
    /// Number of [`MappedRegion`] entries written into `out_regions`.
    pub region_count: usize,
}

/// Fail-closed reason why Ring-3 ELF admission or layout planning was rejected.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElfLoadDeny {
    /// Image declared zero `PT_LOAD` segments.
    EmptySegments,
    /// Image declared more than [`MAX_LOAD_SEGMENTS`] `PT_LOAD` segments.
    TooManySegments,
    /// Image declared an external `PT_INTERP` dynamic linker path.
    ForeignInterpreterForbidden,
    /// Image requested an executable stack (`PT_GNU_STACK` with `PF_X`).
    ExecutableStackForbidden,
    /// Non-PIE `ET_EXEC` binary is forbidden for this trust tier.
    NonPieForbidden,
    /// Binary lacks mandatory `PT_GNU_RELRO` and/or `BIND_NOW`.
    MissingRelroOrBindNow,
    /// Segment requested simultaneous `PF_W` and `PF_X` permissions (`W^X` violation).
    WritableAndExecutableSegment,
    /// Segment had `memsz == 0`.
    ZeroSizedSegment,
    /// Segment had `filesz > memsz`.
    FileszExceedsMemsz,
    /// Segment alignment was non-power-of-two, below `PAGE_SIZE`, above 2 MiB, or violated
    /// ELF page congruence `(vaddr % PAGE_SIZE) == (offset % PAGE_SIZE)`.
    InvalidSegmentAlignment,
    /// Segment attempted to map below [`MIN_USER_VADDR`] (`0x10000`).
    LowAddressMappingForbidden,
    /// Segment exceeded canonical user-half ceiling [`MAX_USER_VADDR`].
    KernelOrNonCanonicalAddress,
    /// Checked virtual address or size arithmetic overflowed `u64`.
    AddressArithmeticOverflow,
    /// Two `PT_LOAD` segments overlapped on at least one virtual page.
    OverlappingLoadSegments,
    /// Total mapped image/TLS memory exceeded the trust tier's `max_memsz_mib` quota.
    MemoryQuotaExceeded,
    /// Entry point did not lie inside any executable (`PF_X`) `PT_LOAD` segment.
    EntryPointOutsideExecutableSegment,
    /// `PT_TLS` descriptor had invalid size or non-power-of-two alignment.
    InvalidTlsSpec,
    /// Requested stack, heap, or `mmap` arena size was unaligned or exceeded bounds.
    InvalidArenaSize,
    /// ASLR hardware entropy seed was zero or degenerate while `require_aslr_entropy == true`.
    WeakAslrEntropy,
    /// Non-toolchain tier attempted to disable ASLR via `DisabledForDifferentialTest`.
    AslrBypassForbiddenForTier,
    /// Planned virtual regions collided (for example an `ET_EXEC` fixed address overlapping
    /// a runtime arena or guard page).
    RegionLayoutCollision,
    /// Caller-provided `out_regions` slice was too small for the complete region plan.
    OutputBufferTooSmall {
        /// Minimum `out_regions.len()` required.
        needed: usize,
    },
}

impl fmt::Display for ElfLoadDeny {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::EmptySegments => write!(f, "ELF image has zero PT_LOAD segments"),
            Self::TooManySegments => write!(f, "ELF image exceeds MAX_LOAD_SEGMENTS"),
            Self::ForeignInterpreterForbidden => write!(f, "foreign PT_INTERP is forbidden"),
            Self::ExecutableStackForbidden => write!(f, "executable stack is forbidden"),
            Self::NonPieForbidden => write!(f, "non-PIE executable forbidden for trust tier"),
            Self::MissingRelroOrBindNow => write!(f, "missing mandatory PT_GNU_RELRO or BIND_NOW"),
            Self::WritableAndExecutableSegment => write!(f, "W^X violation: segment is PF_W|PF_X"),
            Self::ZeroSizedSegment => write!(f, "PT_LOAD segment has memsz == 0"),
            Self::FileszExceedsMemsz => write!(f, "PT_LOAD segment has filesz > memsz"),
            Self::InvalidSegmentAlignment => write!(f, "invalid PT_LOAD alignment or congruence"),
            Self::LowAddressMappingForbidden => write!(f, "mapping below 0x10000 is forbidden"),
            Self::KernelOrNonCanonicalAddress => {
                write!(f, "mapping exceeds canonical user-half ceiling")
            }
            Self::AddressArithmeticOverflow => write!(f, "address or size arithmetic overflow"),
            Self::OverlappingLoadSegments => write!(f, "PT_LOAD segments overlap"),
            Self::MemoryQuotaExceeded => write!(f, "image memsz exceeds trust-tier quota"),
            Self::EntryPointOutsideExecutableSegment => {
                write!(f, "entry point outside executable PT_LOAD segment")
            }
            Self::InvalidTlsSpec => write!(f, "invalid PT_TLS specification"),
            Self::InvalidArenaSize => write!(f, "invalid stack, heap, or mmap arena size"),
            Self::WeakAslrEntropy => write!(f, "weak or zero ASLR hardware entropy"),
            Self::AslrBypassForbiddenForTier => {
                write!(f, "ASLR bypass forbidden for this binary trust tier")
            }
            Self::RegionLayoutCollision => write!(f, "planned virtual regions overlap"),
            Self::OutputBufferTooSmall { needed } => {
                write!(f, "output region buffer too small (need {needed})")
            }
        }
    }
}

impl core::error::Error for ElfLoadDeny {}

/// Policy configuration or `CRNELF01` binary codec error.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum ElfLoaderPolicyError {
    /// Invalid policy bound or setting.
    InvalidPolicy(&'static str),
    /// Persisted `CRNELF01` payload failed magic, version, flags, length, CRC32, or bounds.
    MalformedCodec(&'static str),
}

impl fmt::Display for ElfLoaderPolicyError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidPolicy(msg) => write!(f, "invalid ELF loader policy: {msg}"),
            Self::MalformedCodec(msg) => write!(f, "malformed CRNELF01 policy: {msg}"),
        }
    }
}

impl core::error::Error for ElfLoaderPolicyError {}

/// Hardened Ring-3 ELF admission and ASLR policy persisted via `CRNELF01`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ElfLoaderPolicy {
    /// Enforce strict `W^X` (`PF_W && PF_X` denied).
    pub require_wx_strict: bool,
    /// Require `ET_DYN` PIE for `GeneratedLlmApp`, `SystemService`, and `OwnerInstalledApp`.
    pub require_pie_for_untrusted: bool,
    /// Require `PT_GNU_RELRO` and `BIND_NOW` for `GeneratedLlmApp` and `SystemService`.
    pub require_relro_bind_now: bool,
    /// Require non-degenerate hardware ASLR entropy (forbidding zero/weak seeds).
    pub require_aslr_entropy: bool,
    /// Number of unmapped 4 KiB guard pages placed on each boundary (`1..=MAX_STACK_GUARD_PAGES`).
    pub stack_guard_pages: u16,
    /// Per-tier maximum mapped image+TLS `memsz` ceiling in MiB (`1..=MAX_TIER_MEMSZ_MIB`).
    pub max_memsz_mib: [u32; TRUST_TIER_COUNT],
}

impl Default for ElfLoaderPolicy {
    fn default() -> Self {
        Self {
            require_wx_strict: true,
            require_pie_for_untrusted: true,
            require_relro_bind_now: true,
            require_aslr_entropy: true,
            stack_guard_pages: 4,
            max_memsz_mib: [
                512,   // SystemService
                1_024, // NativeToolchainBinary
                512,   // OwnerInstalledApp
                128,   // GeneratedLlmApp
            ],
        }
    }
}

impl ElfLoaderPolicy {
    /// Returns the configured maximum mapped image `memsz` ceiling in MiB for `tier`.
    pub const fn max_memsz_mib_for(&self, tier: BinaryTrustTier) -> u32 {
        self.max_memsz_mib[tier as usize]
    }

    /// Returns whether `ET_DYN` PIE is required for `tier`.
    pub const fn requires_pie(&self, tier: BinaryTrustTier) -> bool {
        if !self.require_pie_for_untrusted {
            return false;
        }
        matches!(
            tier,
            BinaryTrustTier::GeneratedLlmApp
                | BinaryTrustTier::SystemService
                | BinaryTrustTier::OwnerInstalledApp
        )
    }

    /// Returns whether `PT_GNU_RELRO` + `BIND_NOW` are required for `tier`.
    pub const fn requires_relro_bind_now(&self, tier: BinaryTrustTier) -> bool {
        if !self.require_relro_bind_now {
            return false;
        }
        matches!(
            tier,
            BinaryTrustTier::GeneratedLlmApp | BinaryTrustTier::SystemService
        )
    }

    /// Validates all policy bounds fail-closed.
    pub fn validate(&self) -> Result<(), ElfLoaderPolicyError> {
        if self.stack_guard_pages == 0 || self.stack_guard_pages > MAX_STACK_GUARD_PAGES {
            return Err(ElfLoaderPolicyError::InvalidPolicy(
                "stack_guard_pages must be in 1..=MAX_STACK_GUARD_PAGES",
            ));
        }
        for mib in self.max_memsz_mib {
            if mib == 0 || mib > MAX_TIER_MEMSZ_MIB {
                return Err(ElfLoaderPolicyError::InvalidPolicy(
                    "tier max_memsz_mib must be in 1..=MAX_TIER_MEMSZ_MIB",
                ));
            }
        }
        Ok(())
    }

    /// Validates `spec` and plans a guard-page-protected, ASLR-randomized Ring-3 virtual
    /// address layout directly into `out_regions` with strictly zero heap allocations.
    pub fn validate_and_plan_into(
        &self,
        spec: &ElfImageSpec<'_>,
        tier: BinaryTrustTier,
        aslr: AslrMode,
        out_regions: &mut [MappedRegion],
    ) -> Result<AslrLayoutPlan, ElfLoadDeny> {
        validate_and_plan_into(self, spec, tier, aslr, out_regions)
    }

    /// Encodes this policy directly into a fixed 34-byte CRC32-authenticated `CRNELF01` array
    /// with zero heap allocations.
    pub fn encode_to_array(&self) -> [u8; POLICY_WIRE_LEN] {
        let mut out = [0u8; POLICY_WIRE_LEN];
        out[..8].copy_from_slice(&POLICY_CODEC_MAGIC);
        out[8..10].copy_from_slice(&POLICY_CODEC_VERSION.to_le_bytes());
        let mut flags = 0u16;
        if self.require_wx_strict {
            flags |= FLAG_REQUIRE_WX_STRICT;
        }
        if self.require_pie_for_untrusted {
            flags |= FLAG_REQUIRE_PIE_UNTRUSTED;
        }
        if self.require_relro_bind_now {
            flags |= FLAG_REQUIRE_RELRO_BIND_NOW;
        }
        if self.require_aslr_entropy {
            flags |= FLAG_REQUIRE_ASLR_ENTROPY;
        }
        out[10..12].copy_from_slice(&flags.to_le_bytes());
        out[12..14].copy_from_slice(&self.stack_guard_pages.to_le_bytes());
        for (i, mib) in self.max_memsz_mib.iter().enumerate() {
            let off = 14 + i * 4;
            out[off..off + 4].copy_from_slice(&mib.to_le_bytes());
        }
        let crc = crc32_ieee(&out[..POLICY_WIRE_LEN - 4]);
        out[POLICY_WIRE_LEN - 4..].copy_from_slice(&crc.to_le_bytes());
        out
    }

    /// Encodes this policy into caller-owned `out` with zero allocations once reserved.
    pub fn encode_into(&self, out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(&self.encode_to_array());
    }

    /// Encodes this policy into a deterministic 34-byte CRC32-authenticated `CRNELF01` blob.
    pub fn encode(&self) -> Vec<u8> {
        self.encode_to_array().to_vec()
    }

    /// Decodes and validates a `CRNELF01` binary payload fail-closed.
    pub fn decode(bytes: &[u8]) -> Result<Self, ElfLoaderPolicyError> {
        if bytes.len() != 34 {
            return Err(ElfLoaderPolicyError::MalformedCodec(
                "unexpected payload length",
            ));
        }
        let payload = &bytes[..30];
        let expected_crc = u32::from_le_bytes([bytes[30], bytes[31], bytes[32], bytes[33]]);
        if crc32_ieee(payload) != expected_crc {
            return Err(ElfLoaderPolicyError::MalformedCodec("crc32 mismatch"));
        }

        let mut reader = CodecReader::new(payload);
        let magic = reader.read_bytes::<8>()?;
        if magic != POLICY_CODEC_MAGIC {
            return Err(ElfLoaderPolicyError::MalformedCodec("bad magic"));
        }
        let version = reader.read_u16()?;
        if version != POLICY_CODEC_VERSION {
            return Err(ElfLoaderPolicyError::MalformedCodec("unsupported version"));
        }
        let flags = reader.read_u16()?;
        if (flags & !ALL_POLICY_FLAGS) != 0 {
            return Err(ElfLoaderPolicyError::MalformedCodec("unknown header flags"));
        }
        let stack_guard_pages = reader.read_u16()?;
        let mut max_memsz_mib = [0u32; TRUST_TIER_COUNT];
        for slot in &mut max_memsz_mib {
            *slot = reader.read_u32()?;
        }

        let policy = Self {
            require_wx_strict: (flags & FLAG_REQUIRE_WX_STRICT) != 0,
            require_pie_for_untrusted: (flags & FLAG_REQUIRE_PIE_UNTRUSTED) != 0,
            require_relro_bind_now: (flags & FLAG_REQUIRE_RELRO_BIND_NOW) != 0,
            require_aslr_entropy: (flags & FLAG_REQUIRE_ASLR_ENTROPY) != 0,
            stack_guard_pages,
            max_memsz_mib,
        };
        policy.validate()?;
        Ok(policy)
    }

    /// Decodes a `CRNELF01` payload or falls back to hardened default policy on corruption.
    ///
    /// Returns `(policy, true)` on clean decode and `(Self::default(), false)` on error.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, bool) {
        match Self::decode(bytes) {
            Ok(p) => (p, true),
            Err(_) => (Self::default(), false),
        }
    }

    /// Streams read-only JSON status directly into `out` with zero steady-state allocations.
    pub fn status_json_into(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&LoaderSelftestReport>,
        out: &mut String,
    ) {
        out.clear();
        out.reserve(320);
        out.push_str("{\"ok\":true,\"codec_magic\":\"CRNELF01\",\"codec_version\":");
        push_u64_dec(out, u64::from(POLICY_CODEC_VERSION));
        out.push_str(",\"require_wx_strict\":");
        out.push_str(if self.require_wx_strict {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"require_pie_for_untrusted\":");
        out.push_str(if self.require_pie_for_untrusted {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"require_relro_bind_now\":");
        out.push_str(if self.require_relro_bind_now {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"require_aslr_entropy\":");
        out.push_str(if self.require_aslr_entropy {
            "true"
        } else {
            "false"
        });
        out.push_str(",\"stack_guard_pages\":");
        push_u64_dec(out, u64::from(self.stack_guard_pages));
        out.push_str(",\"max_memsz_mib\":[");
        push_u64_dec(out, u64::from(self.max_memsz_mib[0]));
        out.push(',');
        push_u64_dec(out, u64::from(self.max_memsz_mib[1]));
        out.push(',');
        push_u64_dec(out, u64::from(self.max_memsz_mib[2]));
        out.push(',');
        push_u64_dec(out, u64::from(self.max_memsz_mib[3]));
        out.push_str("],\"selftest_runs\":");
        push_u64_dec(out, selftest_runs);
        out.push_str(",\"last_selftest\":");
        match last_selftest {
            Some(rep) => rep.write_json_object_into(out),
            None => out.push_str("null"),
        }
        out.push_str("}\n");
    }

    /// Formats read-only JSON status for kernel diagnostics endpoints.
    pub fn status_json(
        &self,
        selftest_runs: u64,
        last_selftest: Option<&LoaderSelftestReport>,
    ) -> String {
        let mut out = String::new();
        self.status_json_into(selftest_runs, last_selftest, &mut out);
        out
    }
}

/// Validates a Ring-3 ELF image fail-closed and plans its guard-page-protected ASLR layout
/// directly into `out_regions` with strictly zero heap allocations.
pub fn validate_and_plan_into(
    policy: &ElfLoaderPolicy,
    spec: &ElfImageSpec<'_>,
    tier: BinaryTrustTier,
    aslr: AslrMode,
    out_regions: &mut [MappedRegion],
) -> Result<AslrLayoutPlan, ElfLoadDeny> {
    if spec.segments.is_empty() {
        return Err(ElfLoadDeny::EmptySegments);
    }
    if spec.segments.len() > MAX_LOAD_SEGMENTS {
        return Err(ElfLoadDeny::TooManySegments);
    }
    if spec.has_foreign_interp {
        return Err(ElfLoadDeny::ForeignInterpreterForbidden);
    }
    if spec.has_exec_stack {
        return Err(ElfLoadDeny::ExecutableStackForbidden);
    }
    if policy.requires_pie(tier) && spec.object_type != ElfObjectType::EtDyn {
        return Err(ElfLoadDeny::NonPieForbidden);
    }
    if policy.requires_relro_bind_now(tier) && (!spec.has_gnu_relro || !spec.has_bind_now) {
        return Err(ElfLoadDeny::MissingRelroOrBindNow);
    }

    let entropy_seed = match aslr {
        AslrMode::HardwareEntropy { entropy_u64 } => {
            if policy.require_aslr_entropy && is_weak_entropy(entropy_u64) {
                return Err(ElfLoadDeny::WeakAslrEntropy);
            }
            Some(entropy_u64)
        }
        AslrMode::DisabledForDifferentialTest => {
            if policy.require_aslr_entropy && tier != BinaryTrustTier::NativeToolchainBinary {
                return Err(ElfLoadDeny::AslrBypassForbiddenForTier);
            }
            None
        }
    };

    let guard_pages = u64::from(policy.stack_guard_pages.max(1));
    let guard_bytes = guard_pages
        .checked_mul(PAGE_SIZE)
        .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;

    let stack_bytes =
        resolve_arena_bytes(spec.stack_bytes, DEFAULT_STACK_SIZE_BYTES, 64 * 1024 * 1024)?;
    let heap_bytes =
        resolve_arena_bytes(spec.heap_bytes, DEFAULT_HEAP_ARENA_BYTES, 512 * 1024 * 1024)?;
    let mmap_bytes = resolve_arena_bytes(
        spec.mmap_bytes,
        DEFAULT_MMAP_ARENA_BYTES,
        1024 * 1024 * 1024,
    )?;

    let mut raw_ranges = [(0u64, 0u64); MAX_LOAD_SEGMENTS];
    let mut min_raw_page = u64::MAX;
    let mut max_raw_page = 0u64;
    let mut total_image_bytes = 0u64;

    for (idx, seg) in spec.segments.iter().enumerate() {
        if seg.memsz == 0 {
            return Err(ElfLoadDeny::ZeroSizedSegment);
        }
        if seg.filesz > seg.memsz {
            return Err(ElfLoadDeny::FileszExceedsMemsz);
        }
        if policy.require_wx_strict && seg.flags.is_writable_and_executable() {
            return Err(ElfLoadDeny::WritableAndExecutableSegment);
        }
        if !seg.align.is_power_of_two()
            || seg.align < PAGE_SIZE
            || seg.align > 2 * 1024 * 1024
            || (seg.vaddr % PAGE_SIZE) != (seg.offset % PAGE_SIZE)
        {
            return Err(ElfLoadDeny::InvalidSegmentAlignment);
        }

        let seg_end_raw = seg
            .vaddr
            .checked_add(seg.memsz)
            .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
        let page_start = align_down_page(seg.vaddr);
        let page_end = align_up_page(seg_end_raw)?;
        if page_start >= page_end {
            return Err(ElfLoadDeny::AddressArithmeticOverflow);
        }

        match spec.object_type {
            ElfObjectType::EtExec => {
                if page_start < MIN_USER_VADDR {
                    return Err(ElfLoadDeny::LowAddressMappingForbidden);
                }
                if page_end > MAX_USER_VADDR {
                    return Err(ElfLoadDeny::KernelOrNonCanonicalAddress);
                }
            }
            ElfObjectType::EtDyn => {
                if page_end > MAX_USER_VADDR {
                    return Err(ElfLoadDeny::KernelOrNonCanonicalAddress);
                }
            }
        }

        // Pairwise non-overlap check over page-rounded PT_LOAD ranges (0 allocations).
        for &(prev_start, prev_end) in &raw_ranges[..idx] {
            if page_start < prev_end && prev_start < page_end {
                return Err(ElfLoadDeny::OverlappingLoadSegments);
            }
        }
        raw_ranges[idx] = (page_start, page_end);
        min_raw_page = min_raw_page.min(page_start);
        max_raw_page = max_raw_page.max(page_end);
        total_image_bytes = total_image_bytes
            .checked_add(page_end - page_start)
            .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
    }

    let tls_layout = match spec.tls {
        Some(tls) => {
            if tls.memsz == 0
                || tls.filesz > tls.memsz
                || tls.memsz > MAX_TLS_BYTES
                || !tls.align.is_power_of_two()
                || tls.align > PAGE_SIZE
            {
                return Err(ElfLoadDeny::InvalidTlsSpec);
            }
            let effective_align = tls.align.max(16);
            let aligned_tls_size = align_up(tls.memsz, effective_align)?;
            let total_tls_raw = aligned_tls_size
                .checked_add(TCB_HEADER_BYTES)
                .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
            let map_bytes = align_up_page(total_tls_raw)?;
            total_image_bytes = total_image_bytes
                .checked_add(map_bytes)
                .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
            Some((aligned_tls_size, map_bytes))
        }
        None => None,
    };

    let tier_quota_bytes = u64::from(policy.max_memsz_mib_for(tier))
        .checked_mul(1024 * 1024)
        .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
    let image_span = max_raw_page.saturating_sub(min_raw_page);
    if total_image_bytes > tier_quota_bytes || image_span > tier_quota_bytes {
        return Err(ElfLoadDeny::MemoryQuotaExceeded);
    }

    let needed_regions = spec.segments.len() + 2 + if tls_layout.is_some() { 3 } else { 0 } + 9;
    if out_regions.len() < needed_regions {
        return Err(ElfLoadDeny::OutputBufferTooSmall {
            needed: needed_regions,
        });
    }

    let mut prng_state = entropy_seed.unwrap_or(0);
    let pie_slide = next_slide_bytes(
        entropy_seed.is_some(),
        &mut prng_state,
        BAND_PIE_SLIDE_PAGES,
    );
    let tls_slide = next_slide_bytes(
        entropy_seed.is_some(),
        &mut prng_state,
        BAND_TLS_SLIDE_PAGES,
    );
    let heap_slide = next_slide_bytes(
        entropy_seed.is_some(),
        &mut prng_state,
        BAND_HEAP_SLIDE_PAGES,
    );
    let mmap_slide = next_slide_bytes(
        entropy_seed.is_some(),
        &mut prng_state,
        BAND_MMAP_SLIDE_PAGES,
    );
    let stack_slide = next_slide_bytes(
        entropy_seed.is_some(),
        &mut prng_state,
        BAND_STACK_SLIDE_PAGES,
    );

    let (load_bias, image_base, image_end) = match spec.object_type {
        ElfObjectType::EtExec => (0u64, min_raw_page, max_raw_page),
        ElfObjectType::EtDyn => {
            let target_base = BAND_PIE_START
                .checked_add(pie_slide)
                .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
            if target_base < ASLR_MIN_BASE {
                return Err(ElfLoadDeny::LowAddressMappingForbidden);
            }
            let image_span = max_raw_page - min_raw_page;
            let end = target_base
                .checked_add(image_span)
                .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
            if end > ASLR_MAX_TOP {
                return Err(ElfLoadDeny::KernelOrNonCanonicalAddress);
            }
            let bias = target_base
                .checked_sub(min_raw_page)
                .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
            (bias, target_base, end)
        }
    };

    let entry_point = spec
        .entry_vaddr
        .checked_add(load_bias)
        .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
    let mut entry_valid = false;
    let mut region_count = 0usize;

    // Image lower guard page (must remain >= MIN_USER_VADDR).
    let img_guard_lo = image_base
        .checked_sub(guard_bytes)
        .ok_or(ElfLoadDeny::LowAddressMappingForbidden)?;
    if img_guard_lo < MIN_USER_VADDR {
        return Err(ElfLoadDeny::LowAddressMappingForbidden);
    }
    push_region(
        out_regions,
        &mut region_count,
        MappedRegion {
            start: img_guard_lo,
            end: image_base,
            flags: SegmentFlags::NONE,
            kind: RegionKind::GuardPage,
        },
    )?;

    for (idx, seg) in spec.segments.iter().enumerate() {
        let (raw_start, raw_end) = raw_ranges[idx];
        let start = raw_start
            .checked_add(load_bias)
            .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
        let end = raw_end
            .checked_add(load_bias)
            .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
        let seg_exact_start = seg
            .vaddr
            .checked_add(load_bias)
            .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
        let seg_exact_end = seg_exact_start
            .checked_add(seg.memsz)
            .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
        if seg.flags.contains(SegmentFlags::EXEC)
            && entry_point >= seg_exact_start
            && entry_point < seg_exact_end
        {
            entry_valid = true;
        }
        push_region(
            out_regions,
            &mut region_count,
            MappedRegion {
                start,
                end,
                flags: seg.flags,
                kind: RegionKind::LoadSegment {
                    segment_index: idx as u8,
                },
            },
        )?;
    }

    if !entry_valid {
        return Err(ElfLoadDeny::EntryPointOutsideExecutableSegment);
    }

    // Image upper guard page.
    let img_guard_hi = image_end
        .checked_add(guard_bytes)
        .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
    push_region(
        out_regions,
        &mut region_count,
        MappedRegion {
            start: image_end,
            end: img_guard_hi,
            flags: SegmentFlags::NONE,
            kind: RegionKind::GuardPage,
        },
    )?;

    // Optional PT_TLS + Variant II TCB with guard pages on both sides.
    let mut bands_disjoint = matches!(spec.object_type, ElfObjectType::EtDyn);
    let mut prev_band_end = img_guard_hi;

    let (tcb_fs_base, tls_tcb_neg_offset) =
        if let Some((aligned_tls_size, tls_map_bytes)) = tls_layout {
            let tls_base = BAND_TLS_START
                .checked_add(tls_slide)
                .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
            let tls_guard_lo = tls_base
                .checked_sub(guard_bytes)
                .ok_or(ElfLoadDeny::LowAddressMappingForbidden)?;
            let tls_end = push_guarded_arena(
                out_regions,
                &mut region_count,
                tls_base,
                tls_map_bytes,
                guard_bytes,
                SegmentFlags::READ | SegmentFlags::WRITE,
                RegionKind::TlsBlock,
            )?;
            bands_disjoint &= prev_band_end <= tls_guard_lo;
            prev_band_end = tls_end + guard_bytes;
            let fs_base = tls_base
                .checked_add(aligned_tls_size)
                .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
            let neg_off = -(aligned_tls_size as i64);
            (Some(fs_base), Some(neg_off))
        } else {
            (None, None)
        };

    // Heap arena (RW, NX) with guard pages on both sides.
    let heap_base = BAND_HEAP_START
        .checked_add(heap_slide)
        .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
    let heap_guard_lo = heap_base
        .checked_sub(guard_bytes)
        .ok_or(ElfLoadDeny::LowAddressMappingForbidden)?;
    let heap_end = push_guarded_arena(
        out_regions,
        &mut region_count,
        heap_base,
        heap_bytes,
        guard_bytes,
        SegmentFlags::READ | SegmentFlags::WRITE,
        RegionKind::HeapArena,
    )?;
    bands_disjoint &= prev_band_end <= heap_guard_lo;
    prev_band_end = heap_end + guard_bytes;

    // mmap arena (RW, NX) with guard pages on both sides.
    let mmap_base = BAND_MMAP_START
        .checked_add(mmap_slide)
        .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
    let mmap_guard_lo = mmap_base
        .checked_sub(guard_bytes)
        .ok_or(ElfLoadDeny::LowAddressMappingForbidden)?;
    let mmap_end = push_guarded_arena(
        out_regions,
        &mut region_count,
        mmap_base,
        mmap_bytes,
        guard_bytes,
        SegmentFlags::READ | SegmentFlags::WRITE,
        RegionKind::MmapArena,
    )?;
    bands_disjoint &= prev_band_end <= mmap_guard_lo;
    prev_band_end = mmap_end + guard_bytes;

    // Downward-growing user stack (RW, NX) with guard pages on both sides.
    let stack_bottom = BAND_STACK_START
        .checked_add(stack_slide)
        .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
    let stack_guard_lo = stack_bottom
        .checked_sub(guard_bytes)
        .ok_or(ElfLoadDeny::LowAddressMappingForbidden)?;
    let stack_top = push_guarded_arena(
        out_regions,
        &mut region_count,
        stack_bottom,
        stack_bytes,
        guard_bytes,
        SegmentFlags::READ | SegmentFlags::WRITE,
        RegionKind::UserStack,
    )?;
    bands_disjoint &= prev_band_end <= stack_guard_lo;
    let initial_rsp = stack_top - 16;

    // Universal post-plan audit: canonical bounds, W^X, and pairwise non-overlap across ALL
    // mapped and guard regions. When disjoint ASLR bands already prove zero cross-band overlap,
    // skip the O(R^2) inner scan while keeping exact per-region checks and fallback for ET_EXEC.
    let planned = &out_regions[..region_count];
    if bands_disjoint {
        for a in planned {
            if a.start < MIN_USER_VADDR || a.end > MAX_USER_VADDR || a.start >= a.end {
                return Err(ElfLoadDeny::KernelOrNonCanonicalAddress);
            }
            if !a.start.is_multiple_of(PAGE_SIZE) || !a.end.is_multiple_of(PAGE_SIZE) {
                return Err(ElfLoadDeny::InvalidSegmentAlignment);
            }
            if policy.require_wx_strict && a.flags.is_writable_and_executable() {
                return Err(ElfLoadDeny::WritableAndExecutableSegment);
            }
        }
    } else {
        for (i, a) in planned.iter().enumerate() {
            if a.start < MIN_USER_VADDR || a.end > MAX_USER_VADDR || a.start >= a.end {
                return Err(ElfLoadDeny::KernelOrNonCanonicalAddress);
            }
            if !a.start.is_multiple_of(PAGE_SIZE) || !a.end.is_multiple_of(PAGE_SIZE) {
                return Err(ElfLoadDeny::InvalidSegmentAlignment);
            }
            if policy.require_wx_strict && a.flags.is_writable_and_executable() {
                return Err(ElfLoadDeny::WritableAndExecutableSegment);
            }
            for b in &planned[(i + 1)..] {
                if a.overlaps(*b) {
                    return Err(ElfLoadDeny::RegionLayoutCollision);
                }
            }
        }
    }

    Ok(AslrLayoutPlan {
        load_bias,
        entry_point,
        image_base,
        image_end,
        tcb_fs_base,
        tls_tcb_neg_offset,
        heap_base,
        mmap_base,
        stack_bottom,
        stack_top,
        initial_rsp,
        total_image_bytes,
        region_count,
    })
}

/// Alias delegating directly to [`validate_and_plan_into`] for Ring-3 layout planning.
pub fn plan_ring3_layout_into(
    policy: &ElfLoaderPolicy,
    spec: &ElfImageSpec<'_>,
    tier: BinaryTrustTier,
    aslr: AslrMode,
    out_regions: &mut [MappedRegion],
) -> Result<AslrLayoutPlan, ElfLoadDeny> {
    validate_and_plan_into(policy, spec, tier, aslr, out_regions)
}

fn push_guarded_arena(
    out: &mut [MappedRegion],
    count: &mut usize,
    base: u64,
    size: u64,
    guard_bytes: u64,
    flags: SegmentFlags,
    kind: RegionKind,
) -> Result<u64, ElfLoadDeny> {
    let guard_lo = base
        .checked_sub(guard_bytes)
        .ok_or(ElfLoadDeny::LowAddressMappingForbidden)?;
    let end = base
        .checked_add(size)
        .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
    let guard_hi = end
        .checked_add(guard_bytes)
        .ok_or(ElfLoadDeny::AddressArithmeticOverflow)?;
    if guard_hi > ASLR_MAX_TOP {
        return Err(ElfLoadDeny::KernelOrNonCanonicalAddress);
    }
    push_region(
        out,
        count,
        MappedRegion {
            start: guard_lo,
            end: base,
            flags: SegmentFlags::NONE,
            kind: RegionKind::GuardPage,
        },
    )?;
    push_region(
        out,
        count,
        MappedRegion {
            start: base,
            end,
            flags,
            kind,
        },
    )?;
    push_region(
        out,
        count,
        MappedRegion {
            start: end,
            end: guard_hi,
            flags: SegmentFlags::NONE,
            kind: RegionKind::GuardPage,
        },
    )?;
    Ok(end)
}

fn push_region(
    out: &mut [MappedRegion],
    count: &mut usize,
    region: MappedRegion,
) -> Result<(), ElfLoadDeny> {
    if *count >= out.len() {
        return Err(ElfLoadDeny::OutputBufferTooSmall { needed: *count + 1 });
    }
    out[*count] = region;
    *count += 1;
    Ok(())
}

fn resolve_arena_bytes(
    requested: u64,
    default_bytes: u64,
    max_bytes: u64,
) -> Result<u64, ElfLoadDeny> {
    if requested == 0 {
        return Ok(default_bytes);
    }
    if !requested.is_multiple_of(PAGE_SIZE) || requested > max_bytes {
        return Err(ElfLoadDeny::InvalidArenaSize);
    }
    Ok(requested)
}

const fn is_weak_entropy(seed: u64) -> bool {
    seed == 0 || seed == u64::MAX || seed.count_ones() < 4 || seed.count_zeros() < 4
}

fn next_slide_bytes(randomized: bool, state: &mut u64, max_pages: u64) -> u64 {
    if !randomized {
        return 0;
    }
    let val = splitmix64(state);
    (val % max_pages) * PAGE_SIZE
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

const fn align_down_page(addr: u64) -> u64 {
    addr & !(PAGE_SIZE - 1)
}

fn align_up_page(addr: u64) -> Result<u64, ElfLoadDeny> {
    align_up(addr, PAGE_SIZE)
}

fn align_up(val: u64, align: u64) -> Result<u64, ElfLoadDeny> {
    let mask = align - 1;
    val.checked_add(mask)
        .map(|v| v & !mask)
        .ok_or(ElfLoadDeny::AddressArithmeticOverflow)
}

struct CodecReader<'a> {
    buf: &'a [u8],
    pos: usize,
}

impl<'a> CodecReader<'a> {
    fn new(buf: &'a [u8]) -> Self {
        Self { buf, pos: 0 }
    }

    fn remaining(&self) -> usize {
        self.buf.len().saturating_sub(self.pos)
    }

    fn read_bytes<const N: usize>(&mut self) -> Result<[u8; N], ElfLoaderPolicyError> {
        if self.remaining() < N {
            return Err(ElfLoaderPolicyError::MalformedCodec(
                "unexpected end of buffer",
            ));
        }
        let mut out = [0u8; N];
        out.copy_from_slice(&self.buf[self.pos..self.pos + N]);
        self.pos += N;
        Ok(out)
    }

    fn read_u16(&mut self) -> Result<u16, ElfLoaderPolicyError> {
        Ok(u16::from_le_bytes(self.read_bytes::<2>()?))
    }

    fn read_u32(&mut self) -> Result<u32, ElfLoaderPolicyError> {
        Ok(u32::from_le_bytes(self.read_bytes::<4>()?))
    }
}

/// Summary report returned by [`run_selftest`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LoaderSelftestReport {
    /// `true` when every deterministic ELF loader policy self-test check passed.
    pub passed: bool,
    /// Number of self-test checks that passed.
    pub checks_passed: u32,
    /// Total number of self-test checks executed.
    pub checks_total: u32,
    /// First failing check identifier, if any.
    pub failed_check: Option<&'static str>,
}

impl LoaderSelftestReport {
    /// Streams the self-test report as a JSON object directly into `out` without allocating.
    pub fn write_json_object_into(&self, out: &mut String) {
        write_selftest_summary_json_into(
            out,
            self.passed,
            self.checks_passed,
            self.checks_total,
            self.failed_check,
        );
    }

    /// Renders the self-test report as a JSON object string without trailing newline.
    pub fn to_json_object(&self) -> String {
        let mut out = String::with_capacity(96);
        self.write_json_object_into(&mut out);
        out
    }
}

pub(crate) fn write_selftest_summary_json_into(
    out: &mut String,
    passed: bool,
    checks_passed: u32,
    checks_total: u32,
    failed_check: Option<&'static str>,
) {
    out.push_str("{\"passed\":");
    out.push_str(if passed { "true" } else { "false" });
    out.push_str(",\"checks_passed\":");
    push_u64_dec(out, u64::from(checks_passed));
    out.push_str(",\"checks_total\":");
    push_u64_dec(out, u64::from(checks_total));
    out.push_str(",\"failed_check\":");
    match failed_check {
        Some(name) => {
            out.push('"');
            out.push_str(name);
            out.push('"');
        }
        None => out.push_str("null"),
    }
    out.push('}');
}

type SelftestCheck = (&'static str, fn() -> bool);

/// Executes the built-in deterministic 6-check Ring-3 ELF loader security verification suite.
pub fn run_selftest() -> LoaderSelftestReport {
    let checks: [SelftestCheck; 6] = [
        ("pie_tls_guard_and_aslr_layout", selftest_clean_pie_aslr),
        ("wx_and_exec_stack_rejection", selftest_wx_and_exec_stack),
        ("bounds_overlap_and_elf_bomb", selftest_bounds_and_bomb),
        ("pie_relro_and_interp_guards", selftest_pie_relro_interp),
        ("aslr_entropy_and_diff_mode", selftest_aslr_modes),
        ("codec_crnelf01_roundtrip_and_tamper", selftest_codec),
    ];

    let mut passed_count = 0u32;
    let mut first_failure = None;
    for (name, check) in checks {
        if check() {
            passed_count += 1;
        } else if first_failure.is_none() {
            first_failure = Some(name);
        }
    }
    let total = checks.len() as u32;
    LoaderSelftestReport {
        passed: passed_count == total,
        checks_passed: passed_count,
        checks_total: total,
        failed_check: first_failure,
    }
}

fn sample_pie_segments() -> [ElfSegmentSpec; 3] {
    [
        ElfSegmentSpec {
            vaddr: 0x0,
            offset: 0x0,
            filesz: 0x2000,
            memsz: 0x2000,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ,
        },
        ElfSegmentSpec {
            vaddr: 0x2000,
            offset: 0x2000,
            filesz: 0x4000,
            memsz: 0x4000,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::EXEC,
        },
        ElfSegmentSpec {
            vaddr: 0x6000,
            offset: 0x6000,
            filesz: 0x1000,
            memsz: 0x3000,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::WRITE,
        },
    ]
}

fn dummy_region() -> MappedRegion {
    MappedRegion {
        start: 0,
        end: 0,
        flags: SegmentFlags::NONE,
        kind: RegionKind::GuardPage,
    }
}

fn selftest_clean_pie_aslr() -> bool {
    let policy = ElfLoaderPolicy::default();
    let segs = sample_pie_segments();
    let spec = ElfImageSpec {
        object_type: ElfObjectType::EtDyn,
        entry_vaddr: 0x2100,
        segments: &segs,
        tls: Some(TlsSegmentSpec {
            filesz: 48,
            memsz: 96,
            align: 32,
        }),
        has_exec_stack: false,
        has_gnu_relro: true,
        has_bind_now: true,
        has_foreign_interp: false,
        stack_bytes: 0,
        heap_bytes: 0,
        mmap_bytes: 0,
    };
    let mut r1 = [dummy_region(); MAX_PLANNED_REGIONS];
    let mut r2 = [dummy_region(); MAX_PLANNED_REGIONS];
    let Ok(p1) = policy.validate_and_plan_into(
        &spec,
        BinaryTrustTier::GeneratedLlmApp,
        AslrMode::HardwareEntropy {
            entropy_u64: 0xA5A5_1234_5678_9ABC,
        },
        &mut r1,
    ) else {
        return false;
    };
    let Ok(p2) = policy.validate_and_plan_into(
        &spec,
        BinaryTrustTier::GeneratedLlmApp,
        AslrMode::HardwareEntropy {
            entropy_u64: 0x5A5A_FEDC_BA98_7654,
        },
        &mut r2,
    ) else {
        return false;
    };
    p1.image_base != p2.image_base
        && p1.stack_bottom != p2.stack_bottom
        && p1.tls_tcb_neg_offset == Some(-96)
        && p1.initial_rsp % 16 == 0
}

fn selftest_wx_and_exec_stack() -> bool {
    let policy = ElfLoaderPolicy::default();
    let mut wx_segs = sample_pie_segments();
    wx_segs[1].flags = SegmentFlags::READ | SegmentFlags::WRITE | SegmentFlags::EXEC;
    let wx_spec = ElfImageSpec {
        object_type: ElfObjectType::EtDyn,
        entry_vaddr: 0x2100,
        segments: &wx_segs,
        tls: None,
        has_exec_stack: false,
        has_gnu_relro: true,
        has_bind_now: true,
        has_foreign_interp: false,
        stack_bytes: 0,
        heap_bytes: 0,
        mmap_bytes: 0,
    };
    let mut out = [dummy_region(); MAX_PLANNED_REGIONS];
    let wx_err = policy.validate_and_plan_into(
        &wx_spec,
        BinaryTrustTier::SystemService,
        AslrMode::HardwareEntropy {
            entropy_u64: 0x1122_3344_5566_7788,
        },
        &mut out,
    ) == Err(ElfLoadDeny::WritableAndExecutableSegment);

    let clean_segs = sample_pie_segments();
    let exec_stack_spec = ElfImageSpec {
        object_type: ElfObjectType::EtDyn,
        entry_vaddr: 0x2100,
        segments: &clean_segs,
        tls: None,
        has_exec_stack: true,
        has_gnu_relro: true,
        has_bind_now: true,
        has_foreign_interp: false,
        stack_bytes: 0,
        heap_bytes: 0,
        mmap_bytes: 0,
    };
    let stack_err = policy.validate_and_plan_into(
        &exec_stack_spec,
        BinaryTrustTier::SystemService,
        AslrMode::HardwareEntropy {
            entropy_u64: 0x1122_3344_5566_7788,
        },
        &mut out,
    ) == Err(ElfLoadDeny::ExecutableStackForbidden);
    wx_err && stack_err
}

fn selftest_bounds_and_bomb() -> bool {
    let policy = ElfLoaderPolicy::default();
    let mut out = [dummy_region(); MAX_PLANNED_REGIONS];
    let bomb_segs = [ElfSegmentSpec {
        vaddr: 0x2000,
        offset: 0x2000,
        filesz: 0x1000,
        memsz: 256 * 1024 * 1024, // 256 MiB > GeneratedLlmApp 128 MiB quota!
        align: PAGE_SIZE,
        flags: SegmentFlags::READ | SegmentFlags::EXEC,
    }];
    let bomb_spec = ElfImageSpec {
        object_type: ElfObjectType::EtDyn,
        entry_vaddr: 0x2000,
        segments: &bomb_segs,
        tls: None,
        has_exec_stack: false,
        has_gnu_relro: true,
        has_bind_now: true,
        has_foreign_interp: false,
        stack_bytes: 0,
        heap_bytes: 0,
        mmap_bytes: 0,
    };
    let bomb_err = policy.validate_and_plan_into(
        &bomb_spec,
        BinaryTrustTier::GeneratedLlmApp,
        AslrMode::HardwareEntropy {
            entropy_u64: 0x1122_3344_5566_7788,
        },
        &mut out,
    ) == Err(ElfLoadDeny::MemoryQuotaExceeded);

    let overlap_segs = [
        ElfSegmentSpec {
            vaddr: 0x2000,
            offset: 0x2000,
            filesz: 0x2000,
            memsz: 0x2000,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::EXEC,
        },
        ElfSegmentSpec {
            vaddr: 0x3000,
            offset: 0x3000,
            filesz: 0x1000,
            memsz: 0x1000,
            align: PAGE_SIZE,
            flags: SegmentFlags::READ | SegmentFlags::WRITE,
        },
    ];
    let overlap_spec = ElfImageSpec {
        object_type: ElfObjectType::EtDyn,
        entry_vaddr: 0x2000,
        segments: &overlap_segs,
        tls: None,
        has_exec_stack: false,
        has_gnu_relro: true,
        has_bind_now: true,
        has_foreign_interp: false,
        stack_bytes: 0,
        heap_bytes: 0,
        mmap_bytes: 0,
    };
    let overlap_err = policy.validate_and_plan_into(
        &overlap_spec,
        BinaryTrustTier::SystemService,
        AslrMode::HardwareEntropy {
            entropy_u64: 0x1122_3344_5566_7788,
        },
        &mut out,
    ) == Err(ElfLoadDeny::OverlappingLoadSegments);

    bomb_err && overlap_err
}

fn selftest_pie_relro_interp() -> bool {
    let policy = ElfLoaderPolicy::default();
    let segs = sample_pie_segments();
    let mut out = [dummy_region(); MAX_PLANNED_REGIONS];
    let no_relro = ElfImageSpec {
        object_type: ElfObjectType::EtDyn,
        entry_vaddr: 0x2100,
        segments: &segs,
        tls: None,
        has_exec_stack: false,
        has_gnu_relro: false,
        has_bind_now: true,
        has_foreign_interp: false,
        stack_bytes: 0,
        heap_bytes: 0,
        mmap_bytes: 0,
    };
    let relro_err = policy.validate_and_plan_into(
        &no_relro,
        BinaryTrustTier::GeneratedLlmApp,
        AslrMode::HardwareEntropy {
            entropy_u64: 0x1122_3344_5566_7788,
        },
        &mut out,
    ) == Err(ElfLoadDeny::MissingRelroOrBindNow);

    let foreign = ElfImageSpec {
        has_gnu_relro: true,
        has_foreign_interp: true,
        ..no_relro
    };
    let interp_err = policy.validate_and_plan_into(
        &foreign,
        BinaryTrustTier::GeneratedLlmApp,
        AslrMode::HardwareEntropy {
            entropy_u64: 0x1122_3344_5566_7788,
        },
        &mut out,
    ) == Err(ElfLoadDeny::ForeignInterpreterForbidden);

    relro_err && interp_err
}

fn selftest_aslr_modes() -> bool {
    let policy = ElfLoaderPolicy::default();
    let segs = sample_pie_segments();
    let spec = ElfImageSpec {
        object_type: ElfObjectType::EtDyn,
        entry_vaddr: 0x2100,
        segments: &segs,
        tls: None,
        has_exec_stack: false,
        has_gnu_relro: true,
        has_bind_now: true,
        has_foreign_interp: false,
        stack_bytes: 0,
        heap_bytes: 0,
        mmap_bytes: 0,
    };
    let mut out = [dummy_region(); MAX_PLANNED_REGIONS];
    let zero_err = policy.validate_and_plan_into(
        &spec,
        BinaryTrustTier::GeneratedLlmApp,
        AslrMode::HardwareEntropy { entropy_u64: 0 },
        &mut out,
    ) == Err(ElfLoadDeny::WeakAslrEntropy);

    let bypass_err = policy.validate_and_plan_into(
        &spec,
        BinaryTrustTier::GeneratedLlmApp,
        AslrMode::DisabledForDifferentialTest,
        &mut out,
    ) == Err(ElfLoadDeny::AslrBypassForbiddenForTier);

    let diff_ok = policy
        .validate_and_plan_into(
            &spec,
            BinaryTrustTier::NativeToolchainBinary,
            AslrMode::DisabledForDifferentialTest,
            &mut out,
        )
        .is_ok();

    zero_err && bypass_err && diff_ok
}

fn selftest_codec() -> bool {
    let policy = ElfLoaderPolicy {
        require_wx_strict: true,
        require_pie_for_untrusted: true,
        require_relro_bind_now: true,
        require_aslr_entropy: true,
        stack_guard_pages: 8,
        max_memsz_mib: [256, 2_048, 512, 64],
    };
    let mut blob = policy.encode();
    let (decoded, ok_good) = ElfLoaderPolicy::decode_or_default(&blob);
    let preserved = ok_good && decoded == policy;
    blob[9] ^= 0x01;
    let (fallback, ok_bad) = ElfLoaderPolicy::decode_or_default(&blob);
    preserved && !ok_bad && fallback == ElfLoaderPolicy::default()
}
