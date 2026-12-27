//! Pure, safe, host-testable planner for warm kernel handoff (`kexec`-style CranOS reboot).
//!
//! Parses and validates a target 64-bit `ET_EXEC` or PIE (`ET_DYN`) x86-64 ELF image,
//! verifies its SHA-256 digest against the caller's expected digest, checks that every
//! destination physical range fits inside usable conventional RAM without colliding with
//! the identity-mapped trampoline page, handoff `BootInfo`, GOP framebuffer, ACPI tables,
//! or reserved handoff regions, and computes an overlap-safe relocation copy + BSS zero
//! plan (`CopyOp`s strictly before `ZeroOp`s).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use cranos_boot_info::{KERNEL_VIRT_BASE, MemoryKind, MemoryRegion};
use sha2::{Digest, Sha256};

use crate::gpu_protocol::push_hex_u64_prefixed;
use crate::notices::push_u64_dec;

pub const PAGE_SIZE: u64 = 4096;
/// Keep low 2 MiB clear of legacy BIOS memory and the SMP AP SIPI trampoline (`0x7000..0x9000`).
pub const DEFAULT_MIN_DEST_PHYS: u64 = 2 * 1024 * 1024;
pub const MAX_PROGRAM_HEADERS: usize = 64;
pub const MAX_LOAD_SEGMENTS: usize = 32;
pub const MAX_IMAGE_MEMSZ: u64 = 512 * 1024 * 1024;
/// Maximum architectural x86-64 physical address (52-bit PA space).
pub const MAX_PHYS_ADDR: u64 = 1u64 << 52;
pub const HIGHER_HALF_MIN: u64 = 0xFFFF_8000_0000_0000;
pub const LOW_CANONICAL_LIMIT: u64 = 0x0000_8000_0000_0000;

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const EV_CURRENT: u8 = 1;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 62;
const PT_LOAD: u32 = 1;
const PF_X: u32 = 1 << 0;
const PF_W: u32 = 1 << 1;
const PF_R: u32 = 1 << 2;

/// Half-open physical address range `[start, start + len)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PhysRange {
    pub start: u64,
    pub len: u64,
}

impl PhysRange {
    pub const fn new(start: u64, len: u64) -> Self {
        Self { start, len }
    }

    pub const fn is_empty(self) -> bool {
        self.len == 0
    }

    pub const fn end(self) -> Option<u64> {
        self.start.checked_add(self.len)
    }

    /// Returns `true` when both ranges are non-empty and share at least one byte.
    pub fn overlaps(self, other: Self) -> bool {
        if self.len == 0 || other.len == 0 {
            return false;
        }
        let (Some(a_end), Some(b_end)) = (self.end(), other.end()) else {
            return true;
        };
        self.start < b_end && other.start < a_end
    }

    /// Expands `[start, start + len)` outward to 4 KiB page boundaries.
    pub fn page_aligned(self) -> Option<Self> {
        if self.len == 0 {
            return Some(Self::new(self.start & !(PAGE_SIZE - 1), 0));
        }
        let raw_end = self.end()?;
        let start = page_down(self.start);
        let end = page_up(raw_end)?;
        Some(Self::new(start, end - start))
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ElfKind {
    Exec,
    Pie,
}

impl ElfKind {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Exec => "exec",
            Self::Pie => "pie",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SegmentFlags {
    pub read: bool,
    pub write: bool,
    pub execute: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PlannedSegment {
    pub index: usize,
    pub file_offset: u64,
    pub filesz: u64,
    pub memsz: u64,
    pub vaddr: u64,
    pub paddr: u64,
    pub align: u64,
    pub flags: SegmentFlags,
}

impl PlannedSegment {
    pub fn phys_range(&self) -> Option<PhysRange> {
        self.paddr.checked_add(self.memsz)?;
        Some(PhysRange::new(self.paddr, self.memsz))
    }

    pub fn phys_page_range(&self) -> Option<PhysRange> {
        self.phys_range()?.page_aligned()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CopyDirection {
    Forward,
    Backward,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CopyOp {
    pub segment_index: usize,
    pub src_phys: u64,
    pub dst_phys: u64,
    pub len: u64,
    pub direction: CopyDirection,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ZeroOp {
    pub segment_index: usize,
    pub dst_phys: u64,
    pub len: u64,
}

#[derive(Clone, Debug)]
pub struct HandoffConstraints<'a> {
    pub memory_map: &'a [MemoryRegion],
    pub trampoline: PhysRange,
    pub boot_info: PhysRange,
    pub framebuffer: Option<PhysRange>,
    pub acpi_rsdp_phys: u64,
    pub acpi_ranges: &'a [PhysRange],
    pub reserved_ranges: &'a [PhysRange],
    pub source_phys_base: u64,
    /// Optional explicit page-aligned destination physical base.
    ///
    /// - For higher-half `cranos-kernel` `ET_EXEC` (where `p_paddr >= HIGHER_HALF_MIN`) and
    ///   PIE (`ET_DYN`) ELFs: places the image at `Some(base)`, or auto-selects a clean region
    ///   inside usable conventional RAM when `None`.
    /// - For low-`p_paddr` `ET_EXEC` ELFs (`p_paddr < MAX_PHYS_ADDR`): uses each segment's
    ///   exact `p_paddr` when `None`, or relocates relative to `base` when `Some(base)`.
    pub target_phys_base: Option<u64>,
    /// Higher-half virtual load base applied to low-relative PIE (`ET_DYN`) ELFs.
    pub pie_virt_base: u64,
    /// Minimum allowed physical destination address.
    pub min_dest_phys: u64,
}

impl<'a> HandoffConstraints<'a> {
    pub fn new(
        memory_map: &'a [MemoryRegion],
        trampoline: PhysRange,
        boot_info: PhysRange,
        source_phys_base: u64,
    ) -> Self {
        Self {
            memory_map,
            trampoline,
            boot_info,
            framebuffer: None,
            acpi_rsdp_phys: 0,
            acpi_ranges: &[],
            reserved_ranges: &[],
            source_phys_base,
            target_phys_base: None,
            pie_virt_base: KERNEL_VIRT_BASE,
            min_dest_phys: DEFAULT_MIN_DEST_PHYS,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct WarmHandoffPlan {
    pub elf_kind: ElfKind,
    pub sha256: [u8; 32],
    pub entry_virt: u64,
    pub virt_base: u64,
    pub virt_end: u64,
    pub dest_phys_base: u64,
    pub dest_phys_end: u64,
    pub image_size: u64,
    pub segments: Vec<PlannedSegment>,
    pub copy_ops: Vec<CopyOp>,
    pub zero_ops: Vec<ZeroOp>,
}

impl Default for WarmHandoffPlan {
    fn default() -> Self {
        Self::empty()
    }
}

impl WarmHandoffPlan {
    /// Creates an empty reusable plan buffer for [`plan_warm_handoff_into`].
    pub fn empty() -> Self {
        Self {
            elf_kind: ElfKind::Exec,
            sha256: [0u8; 32],
            entry_virt: 0,
            virt_base: 0,
            virt_end: 0,
            dest_phys_base: 0,
            dest_phys_end: 0,
            image_size: 0,
            segments: Vec::new(),
            copy_ops: Vec::new(),
            zero_ops: Vec::new(),
        }
    }

    pub fn total_copy_bytes(&self) -> u64 {
        self.copy_ops
            .iter()
            .fold(0u64, |acc, op| acc.saturating_add(op.len))
    }

    pub fn total_bss_bytes(&self) -> u64 {
        self.zero_ops
            .iter()
            .fold(0u64, |acc, op| acc.saturating_add(op.len))
    }

    /// Appends the relocation plan summary as compact JSON directly into `out` without clearing
    /// existing content or invoking `core::fmt` (0 heap allocations when `out` has capacity).
    pub fn append_status_json_into(&self, out: &mut String) {
        out.push_str("{\"elf_kind\":\"");
        out.push_str(self.elf_kind.as_str());
        out.push_str("\",\"sha256\":\"");
        write_sha256_hex_into(&self.sha256, out);
        out.push_str("\",\"entry_virt\":");
        push_u64_dec(out, self.entry_virt);
        out.push_str(",\"dest_phys_base\":");
        push_u64_dec(out, self.dest_phys_base);
        out.push_str(",\"dest_phys_end\":");
        push_u64_dec(out, self.dest_phys_end);
        out.push_str(",\"image_size\":");
        push_u64_dec(out, self.image_size);
        out.push_str(",\"segments\":");
        push_u64_dec(out, self.segments.len() as u64);
        out.push_str(",\"copy_ops\":");
        push_u64_dec(out, self.copy_ops.len() as u64);
        out.push_str(",\"zero_ops\":");
        push_u64_dec(out, self.zero_ops.len() as u64);
        out.push_str(",\"copy_bytes\":");
        push_u64_dec(out, self.total_copy_bytes());
        out.push_str(",\"bss_bytes\":");
        push_u64_dec(out, self.total_bss_bytes());
        out.push('}');
    }

    /// Formats the relocation plan summary as compact JSON directly into `out` with zero heap
    /// allocations when `out` has capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        self.append_status_json_into(out);
    }
}

/// Reusable scratch buffers for zero-allocation steady-state [`plan_warm_handoff_into`] and
/// [`reserve_regions_in_memory_map_into`].
#[derive(Clone, Debug, Default)]
pub struct WarmHandoffScratch {
    acpi_hazards: Vec<PhysRange>,
    reserved_hazards: Vec<PhysRange>,
    raw_usable: Vec<(u64, u64)>,
    usable_intervals: Vec<PhysRange>,
    forbidden: Vec<PhysRange>,
    blocks: Vec<(u64, u64)>,
    norm_ranges: Vec<(u64, u64)>,
    merged_ranges: Vec<(u64, u64)>,
}

impl WarmHandoffScratch {
    pub const fn new() -> Self {
        Self {
            acpi_hazards: Vec::new(),
            reserved_hazards: Vec::new(),
            raw_usable: Vec::new(),
            usable_intervals: Vec::new(),
            forbidden: Vec::new(),
            blocks: Vec::new(),
            norm_ranges: Vec::new(),
            merged_ranges: Vec::new(),
        }
    }
}

/// Pure ELF summary returned by preflight parsing before destination placement.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ValidatedElfSummary {
    pub elf_kind: ElfKind,
    pub sha256: [u8; 32],
    pub entry_virt: u64,
    pub virt_base: u64,
    pub virt_end: u64,
    pub image_size: u64,
    pub segment_count: usize,
    pub total_filesz: u64,
    pub total_bss_bytes: u64,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum WarmHandoffError {
    DigestMismatch {
        expected: [u8; 32],
        actual: [u8; 32],
    },
    ElfTooSmall {
        len: usize,
    },
    InvalidElfMagic,
    UnsupportedElfClassOrEndian {
        class: u8,
        data: u8,
    },
    UnsupportedElfVersion {
        ident_version: u8,
        header_version: u32,
    },
    UnsupportedElfType {
        e_type: u16,
    },
    UnsupportedElfMachine {
        e_machine: u16,
    },
    InvalidProgramHeaderTable {
        phoff: u64,
        phentsize: u16,
        phnum: u16,
    },
    TooManyLoadSegments {
        count: usize,
        max: usize,
    },
    NoLoadSegments,
    SegmentFileExceedsMem {
        index: usize,
        filesz: u64,
        memsz: u64,
    },
    SegmentOutOfBounds {
        index: usize,
        offset: u64,
        filesz: u64,
        elf_len: usize,
    },
    SegmentWriteExecuteViolation {
        index: usize,
    },
    SegmentAddressOverflow {
        index: usize,
    },
    SegmentInvalidAlignment {
        index: usize,
        align: u64,
    },
    SegmentPageOffsetMismatch {
        index: usize,
        vaddr: u64,
        paddr: u64,
    },
    SegmentInconsistentPaddrSpace {
        index: usize,
        paddr: u64,
    },
    NonCanonicalAddress {
        addr: u64,
    },
    ImageTooLarge {
        size: u64,
        max: u64,
    },
    OverlappingVirtualSegments {
        first: usize,
        second: usize,
    },
    OverlappingPhysicalSegments {
        first: usize,
        second: usize,
    },
    ConflictingVirtualPageMapping {
        first: usize,
        second: usize,
        page_vaddr: u64,
    },
    EntryOutsideExecutableSegment {
        entry_virt: u64,
    },
    InvalidConstraint {
        reason: &'static str,
    },
    DestinationBelowMinPhys {
        paddr: u64,
        min_phys: u64,
    },
    CollidesWithTrampoline {
        segment: usize,
        dest: PhysRange,
        trampoline: PhysRange,
    },
    CollidesWithBootInfo {
        segment: usize,
        dest: PhysRange,
        boot_info: PhysRange,
    },
    CollidesWithFramebuffer {
        segment: usize,
        dest: PhysRange,
        framebuffer: PhysRange,
    },
    CollidesWithAcpi {
        segment: usize,
        dest: PhysRange,
        acpi: PhysRange,
    },
    CollidesWithReserved {
        segment: usize,
        dest: PhysRange,
        reserved: PhysRange,
    },
    OutsideUsableRam {
        segment: usize,
        dest: PhysRange,
    },
    NoUsableDestination {
        required_size: u64,
    },
    RelocationCycle {
        segments: Vec<usize>,
    },
    MemoryMapOverflow {
        required: usize,
        max: usize,
    },
}

struct Sha256HexFmt<'a>(&'a [u8; 32]);

impl fmt::Display for Sha256HexFmt<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        const HEX: &[u8; 16] = b"0123456789abcdef";
        let mut buf = [0u8; 64];
        for (i, &b) in self.0.iter().enumerate() {
            buf[i * 2] = HEX[(b >> 4) as usize];
            buf[i * 2 + 1] = HEX[(b & 0x0F) as usize];
        }
        f.write_str(core::str::from_utf8(&buf).unwrap_or(""))
    }
}

impl fmt::Display for WarmHandoffError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::DigestMismatch { expected, actual } => write!(
                f,
                "kernel ELF SHA-256 mismatch (expected {}, got {})",
                Sha256HexFmt(expected),
                Sha256HexFmt(actual)
            ),
            Self::ElfTooSmall { len } => write!(f, "kernel ELF too small ({len} bytes)"),
            Self::InvalidElfMagic => write!(f, "invalid ELF magic"),
            Self::UnsupportedElfClassOrEndian { class, data } => {
                write!(
                    f,
                    "unsupported ELF class={class} data={data} (want ELF64 LE)"
                )
            }
            Self::UnsupportedElfVersion {
                ident_version,
                header_version,
            } => write!(
                f,
                "unsupported ELF version ident={ident_version} hdr={header_version}"
            ),
            Self::UnsupportedElfType { e_type } => {
                write!(
                    f,
                    "unsupported ELF e_type={e_type} (want ET_EXEC or ET_DYN)"
                )
            }
            Self::UnsupportedElfMachine { e_machine } => {
                write!(f, "unsupported ELF e_machine={e_machine} (want x86_64=62)")
            }
            Self::InvalidProgramHeaderTable {
                phoff,
                phentsize,
                phnum,
            } => write!(
                f,
                "invalid ELF program header table (phoff={phoff:#x} phentsize={phentsize} phnum={phnum})"
            ),
            Self::TooManyLoadSegments { count, max } => {
                write!(f, "too many PT_LOAD segments ({count} > {max})")
            }
            Self::NoLoadSegments => write!(f, "ELF has no non-empty PT_LOAD segments"),
            Self::SegmentFileExceedsMem {
                index,
                filesz,
                memsz,
            } => write!(
                f,
                "PT_LOAD[{index}] p_filesz ({filesz:#x}) exceeds p_memsz ({memsz:#x})"
            ),
            Self::SegmentOutOfBounds {
                index,
                offset,
                filesz,
                elf_len,
            } => write!(
                f,
                "PT_LOAD[{index}] file range {offset:#x}+{filesz:#x} exceeds ELF size {elf_len:#x}"
            ),
            Self::SegmentWriteExecuteViolation { index } => {
                write!(
                    f,
                    "PT_LOAD[{index}] sets both PF_W and PF_X (W^X violation)"
                )
            }
            Self::SegmentAddressOverflow { index } => {
                write!(f, "PT_LOAD[{index}] address + size overflow")
            }
            Self::SegmentInvalidAlignment { index, align } => {
                write!(f, "PT_LOAD[{index}] non-power-of-two alignment {align:#x}")
            }
            Self::SegmentPageOffsetMismatch {
                index,
                vaddr,
                paddr,
            } => write!(
                f,
                "PT_LOAD[{index}] page offset mismatch (vaddr={vaddr:#x}, paddr={paddr:#x})"
            ),
            Self::SegmentInconsistentPaddrSpace { index, paddr } => {
                write!(
                    f,
                    "PT_LOAD[{index}] inconsistent p_paddr space ({paddr:#x})"
                )
            }
            Self::NonCanonicalAddress { addr } => {
                write!(f, "non-canonical x86-64 virtual address {addr:#x}")
            }
            Self::ImageTooLarge { size, max } => {
                write!(f, "kernel image size {size:#x} exceeds limit {max:#x}")
            }
            Self::OverlappingVirtualSegments { first, second } => {
                write!(
                    f,
                    "overlapping virtual PT_LOAD segments [{first}] and [{second}]"
                )
            }
            Self::OverlappingPhysicalSegments { first, second } => {
                write!(
                    f,
                    "overlapping physical PT_LOAD segments [{first}] and [{second}]"
                )
            }
            Self::ConflictingVirtualPageMapping {
                first,
                second,
                page_vaddr,
            } => write!(
                f,
                "PT_LOAD[{first}] and PT_LOAD[{second}] map virtual page {page_vaddr:#x} to different physical pages"
            ),
            Self::EntryOutsideExecutableSegment { entry_virt } => write!(
                f,
                "ELF e_entry {entry_virt:#x} is outside file-backed executable PT_LOAD segments"
            ),
            Self::InvalidConstraint { reason } => write!(f, "invalid handoff constraint: {reason}"),
            Self::DestinationBelowMinPhys { paddr, min_phys } => {
                write!(
                    f,
                    "destination {paddr:#x} is below minimum physical base {min_phys:#x}"
                )
            }
            Self::CollidesWithTrampoline {
                segment,
                dest,
                trampoline,
            } => write!(
                f,
                "PT_LOAD[{segment}] {:#x}..{:#x} collides with trampoline {:#x}..{:#x}",
                dest.start,
                dest.start.saturating_add(dest.len),
                trampoline.start,
                trampoline.start.saturating_add(trampoline.len)
            ),
            Self::CollidesWithBootInfo {
                segment,
                dest,
                boot_info,
            } => write!(
                f,
                "PT_LOAD[{segment}] {:#x}..{:#x} collides with BootInfo {:#x}..{:#x}",
                dest.start,
                dest.start.saturating_add(dest.len),
                boot_info.start,
                boot_info.start.saturating_add(boot_info.len)
            ),
            Self::CollidesWithFramebuffer {
                segment,
                dest,
                framebuffer,
            } => write!(
                f,
                "PT_LOAD[{segment}] {:#x}..{:#x} collides with framebuffer {:#x}..{:#x}",
                dest.start,
                dest.start.saturating_add(dest.len),
                framebuffer.start,
                framebuffer.start.saturating_add(framebuffer.len)
            ),
            Self::CollidesWithAcpi {
                segment,
                dest,
                acpi,
            } => write!(
                f,
                "PT_LOAD[{segment}] {:#x}..{:#x} collides with ACPI {:#x}..{:#x}",
                dest.start,
                dest.start.saturating_add(dest.len),
                acpi.start,
                acpi.start.saturating_add(acpi.len)
            ),
            Self::CollidesWithReserved {
                segment,
                dest,
                reserved,
            } => write!(
                f,
                "PT_LOAD[{segment}] {:#x}..{:#x} collides with reserved handoff range {:#x}..{:#x}",
                dest.start,
                dest.start.saturating_add(dest.len),
                reserved.start,
                reserved.start.saturating_add(reserved.len)
            ),
            Self::OutsideUsableRam { segment, dest } => write!(
                f,
                "PT_LOAD[{segment}] {:#x}..{:#x} is not fully backed by usable conventional RAM",
                dest.start,
                dest.start.saturating_add(dest.len)
            ),
            Self::NoUsableDestination { required_size } => write!(
                f,
                "no usable conventional RAM region can hold {required_size:#x}-byte kernel image"
            ),
            Self::RelocationCycle { segments } => write!(
                f,
                "source/destination relocation cycle across PT_LOAD segments {segments:?}"
            ),
            Self::MemoryMapOverflow { required, max } => write!(
                f,
                "updated memory map requires {required} entries (max {max})"
            ),
        }
    }
}

#[inline]
pub const fn page_down(addr: u64) -> u64 {
    addr & !(PAGE_SIZE - 1)
}

#[inline]
pub const fn page_up(addr: u64) -> Option<u64> {
    match addr.checked_add(PAGE_SIZE - 1) {
        Some(v) => Some(v & !(PAGE_SIZE - 1)),
        None => None,
    }
}

pub fn compute_sha256(bytes: &[u8]) -> [u8; 32] {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    hasher.finalize().into()
}

pub fn parse_sha256_hex(hex: &str) -> Option<[u8; 32]> {
    let trimmed = hex.trim();
    if trimmed.len() != 64 {
        return None;
    }
    let mut out = [0u8; 32];
    let bytes = trimmed.as_bytes();
    for (i, slot) in out.iter_mut().enumerate() {
        let hi = hex_nibble(bytes[i * 2])?;
        let lo = hex_nibble(bytes[i * 2 + 1])?;
        *slot = (hi << 4) | lo;
    }
    Some(out)
}

/// Appends lowercase 64-character hexadecimal SHA-256 into `out` without allocating when `out`
/// has capacity.
pub fn write_sha256_hex_into(digest: &[u8; 32], out: &mut String) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 64];
    for (i, &b) in digest.iter().enumerate() {
        buf[i * 2] = HEX[(b >> 4) as usize];
        buf[i * 2 + 1] = HEX[(b & 0x0F) as usize];
    }
    out.push_str(core::str::from_utf8(&buf).unwrap_or(""));
}

pub fn format_sha256_hex(digest: &[u8; 32]) -> String {
    let mut out = String::with_capacity(64);
    write_sha256_hex_into(digest, &mut out);
    out
}

fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn digests_equal(a: &[u8; 32], b: &[u8; 32]) -> bool {
    let mut diff = 0u8;
    for i in 0..32 {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

fn rd_u16(b: &[u8], off: usize) -> Option<u16> {
    Some(u16::from_le_bytes(b.get(off..off + 2)?.try_into().ok()?))
}

fn rd_u32(b: &[u8], off: usize) -> Option<u32> {
    Some(u32::from_le_bytes(b.get(off..off + 4)?.try_into().ok()?))
}

fn rd_u64(b: &[u8], off: usize) -> Option<u64> {
    Some(u64::from_le_bytes(b.get(off..off + 8)?.try_into().ok()?))
}

fn is_canonical(addr: u64) -> bool {
    !(LOW_CANONICAL_LIMIT..HIGHER_HALF_MIN).contains(&addr)
}

#[derive(Clone, Copy)]
struct RawSegment {
    index: usize,
    file_offset: u64,
    filesz: u64,
    memsz: u64,
    vaddr: u64,
    paddr: u64,
    align: u64,
    flags: SegmentFlags,
}

impl RawSegment {
    const ZERO: Self = Self {
        index: 0,
        file_offset: 0,
        filesz: 0,
        memsz: 0,
        vaddr: 0,
        paddr: 0,
        align: 0,
        flags: SegmentFlags {
            read: false,
            write: false,
            execute: false,
        },
    };
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PaddrMode {
    // Higher-half `p_paddr` (standard `cranos-kernel` `linker.ld` layout) or PIE (`ET_DYN`):
    // physical placement is relative to a chosen `dest_phys_base`.
    Relocatable,
    // Explicit physical `p_paddr` below `MAX_PHYS_ADDR`.
    ExplicitPhysical,
}

struct ParsedElf {
    elf_kind: ElfKind,
    sha256: [u8; 32],
    entry_virt: u64,
    virt_base: u64,
    virt_end: u64,
    paddr_mode: PaddrMode,
    min_raw_paddr_aligned: u64,
    max_raw_paddr_aligned: u64,
    segment_count: usize,
    segments: [RawSegment; MAX_LOAD_SEGMENTS],
}

fn parse_and_verify_elf(
    elf: &[u8],
    expected_sha256: [u8; 32],
    pie_virt_base: u64,
) -> Result<ParsedElf, WarmHandoffError> {
    let actual = compute_sha256(elf);
    if !digests_equal(&actual, &expected_sha256) {
        return Err(WarmHandoffError::DigestMismatch {
            expected: expected_sha256,
            actual,
        });
    }
    if elf.len() < 64 {
        return Err(WarmHandoffError::ElfTooSmall { len: elf.len() });
    }
    if elf[0..4] != ELF_MAGIC {
        return Err(WarmHandoffError::InvalidElfMagic);
    }
    if elf[4] != ELFCLASS64 || elf[5] != ELFDATA2LSB {
        return Err(WarmHandoffError::UnsupportedElfClassOrEndian {
            class: elf[4],
            data: elf[5],
        });
    }
    let e_version = rd_u32(elf, 20).ok_or(WarmHandoffError::ElfTooSmall { len: elf.len() })?;
    if elf[6] != EV_CURRENT || e_version != u32::from(EV_CURRENT) {
        return Err(WarmHandoffError::UnsupportedElfVersion {
            ident_version: elf[6],
            header_version: e_version,
        });
    }
    let e_type = rd_u16(elf, 16).ok_or(WarmHandoffError::ElfTooSmall { len: elf.len() })?;
    let elf_kind = match e_type {
        ET_EXEC => ElfKind::Exec,
        ET_DYN => ElfKind::Pie,
        other => return Err(WarmHandoffError::UnsupportedElfType { e_type: other }),
    };
    let e_machine = rd_u16(elf, 18).ok_or(WarmHandoffError::ElfTooSmall { len: elf.len() })?;
    if e_machine != EM_X86_64 {
        return Err(WarmHandoffError::UnsupportedElfMachine { e_machine });
    }
    let raw_entry = rd_u64(elf, 24).ok_or(WarmHandoffError::ElfTooSmall { len: elf.len() })?;
    let e_phoff = rd_u64(elf, 32).ok_or(WarmHandoffError::ElfTooSmall { len: elf.len() })?;
    let e_ehsize = rd_u16(elf, 52).ok_or(WarmHandoffError::ElfTooSmall { len: elf.len() })?;
    let e_phentsize = rd_u16(elf, 54).ok_or(WarmHandoffError::ElfTooSmall { len: elf.len() })?;
    let e_phnum = rd_u16(elf, 56).ok_or(WarmHandoffError::ElfTooSmall { len: elf.len() })?;

    if e_ehsize < 64
        || e_phentsize < 56
        || e_phnum == 0
        || usize::from(e_phnum) > MAX_PROGRAM_HEADERS
    {
        return Err(WarmHandoffError::InvalidProgramHeaderTable {
            phoff: e_phoff,
            phentsize: e_phentsize,
            phnum: e_phnum,
        });
    }
    let table_bytes = u64::from(e_phnum)
        .checked_mul(u64::from(e_phentsize))
        .ok_or(WarmHandoffError::InvalidProgramHeaderTable {
            phoff: e_phoff,
            phentsize: e_phentsize,
            phnum: e_phnum,
        })?;
    let table_end =
        e_phoff
            .checked_add(table_bytes)
            .ok_or(WarmHandoffError::InvalidProgramHeaderTable {
                phoff: e_phoff,
                phentsize: e_phentsize,
                phnum: e_phnum,
            })?;
    if table_end > elf.len() as u64 {
        return Err(WarmHandoffError::InvalidProgramHeaderTable {
            phoff: e_phoff,
            phentsize: e_phentsize,
            phnum: e_phnum,
        });
    }

    let mut raw_segments = [RawSegment::ZERO; MAX_LOAD_SEGMENTS];
    let mut load_count = 0usize;
    for i in 0..usize::from(e_phnum) {
        let ph = (e_phoff as usize) + i * usize::from(e_phentsize);
        let p_type = rd_u32(elf, ph).ok_or(WarmHandoffError::InvalidProgramHeaderTable {
            phoff: e_phoff,
            phentsize: e_phentsize,
            phnum: e_phnum,
        })?;
        if p_type != PT_LOAD {
            continue;
        }
        let p_flags = rd_u32(elf, ph + 4).unwrap_or(0);
        let p_offset = rd_u64(elf, ph + 8).unwrap_or(0);
        let p_vaddr = rd_u64(elf, ph + 16).unwrap_or(0);
        let p_paddr = rd_u64(elf, ph + 24).unwrap_or(0);
        let p_filesz = rd_u64(elf, ph + 32).unwrap_or(0);
        let p_memsz = rd_u64(elf, ph + 40).unwrap_or(0);
        let p_align = rd_u64(elf, ph + 48).unwrap_or(0);

        if p_filesz > p_memsz {
            return Err(WarmHandoffError::SegmentFileExceedsMem {
                index: i,
                filesz: p_filesz,
                memsz: p_memsz,
            });
        }
        if (p_flags & PF_W) != 0 && (p_flags & PF_X) != 0 {
            return Err(WarmHandoffError::SegmentWriteExecuteViolation { index: i });
        }
        if p_align > 1 && !p_align.is_power_of_two() {
            return Err(WarmHandoffError::SegmentInvalidAlignment {
                index: i,
                align: p_align,
            });
        }
        if p_memsz == 0 {
            continue;
        }
        if p_filesz > 0 {
            let file_end =
                p_offset
                    .checked_add(p_filesz)
                    .ok_or(WarmHandoffError::SegmentOutOfBounds {
                        index: i,
                        offset: p_offset,
                        filesz: p_filesz,
                        elf_len: elf.len(),
                    })?;
            if file_end > elf.len() as u64 {
                return Err(WarmHandoffError::SegmentOutOfBounds {
                    index: i,
                    offset: p_offset,
                    filesz: p_filesz,
                    elf_len: elf.len(),
                });
            }
        }
        let _ = p_vaddr
            .checked_add(p_memsz)
            .ok_or(WarmHandoffError::SegmentAddressOverflow { index: i })?;
        let _ = p_paddr
            .checked_add(p_memsz)
            .ok_or(WarmHandoffError::SegmentAddressOverflow { index: i })?;

        let new_count = load_count + 1;
        if new_count > MAX_LOAD_SEGMENTS {
            return Err(WarmHandoffError::TooManyLoadSegments {
                count: new_count,
                max: MAX_LOAD_SEGMENTS,
            });
        }
        raw_segments[load_count] = RawSegment {
            index: i,
            file_offset: p_offset,
            filesz: p_filesz,
            memsz: p_memsz,
            vaddr: p_vaddr,
            paddr: p_paddr,
            align: p_align,
            flags: SegmentFlags {
                read: (p_flags & PF_R) != 0,
                write: (p_flags & PF_W) != 0,
                execute: (p_flags & PF_X) != 0,
            },
        };
        load_count = new_count;
    }

    if load_count == 0 {
        return Err(WarmHandoffError::NoLoadSegments);
    }
    let segs = &mut raw_segments[..load_count];

    // Resolve virtual base (applying `pie_virt_base` for low-linked ET_DYN PIE images).
    let pie_shift = if elf_kind == ElfKind::Pie {
        let all_low = segs.iter().all(|s| s.vaddr < LOW_CANONICAL_LIMIT);
        let all_high = segs.iter().all(|s| s.vaddr >= HIGHER_HALF_MIN);
        if all_low {
            if !is_canonical(pie_virt_base) || (pie_virt_base & (PAGE_SIZE - 1)) != 0 {
                return Err(WarmHandoffError::InvalidConstraint {
                    reason: "pie_virt_base must be canonical and page-aligned",
                });
            }
            pie_virt_base
        } else if all_high {
            0
        } else {
            return Err(WarmHandoffError::NonCanonicalAddress {
                addr: segs[0].vaddr,
            });
        }
    } else {
        0
    };

    let entry_virt = raw_entry
        .checked_add(pie_shift)
        .ok_or(WarmHandoffError::NonCanonicalAddress { addr: raw_entry })?;
    if !is_canonical(entry_virt) {
        return Err(WarmHandoffError::NonCanonicalAddress { addr: entry_virt });
    }

    let mut min_vaddr = u64::MAX;
    let mut max_vend = 0u64;
    for seg in segs.iter_mut() {
        let vaddr = seg
            .vaddr
            .checked_add(pie_shift)
            .ok_or(WarmHandoffError::SegmentAddressOverflow { index: seg.index })?;
        let vend = vaddr
            .checked_add(seg.memsz)
            .ok_or(WarmHandoffError::SegmentAddressOverflow { index: seg.index })?;
        if !is_canonical(vaddr) || !is_canonical(vend.saturating_sub(1)) {
            return Err(WarmHandoffError::NonCanonicalAddress { addr: vaddr });
        }
        // Reject a segment that spans across the non-canonical hole.
        if (vaddr < LOW_CANONICAL_LIMIT) != (vend.saturating_sub(1) < LOW_CANONICAL_LIMIT) {
            return Err(WarmHandoffError::NonCanonicalAddress { addr: vend });
        }
        seg.vaddr = vaddr;
        if pie_shift != 0 {
            // PIE physical addresses are relative offsets derived from shifted vaddr.
            seg.paddr = vaddr;
        }
        min_vaddr = min_vaddr.min(vaddr);
        max_vend = max_vend.max(vend);
    }

    // Verify all virtual segment spans are pairwise disjoint.
    for i in 0..segs.len() {
        let a = segs[i];
        let a_end = a.vaddr + a.memsz;
        for b in &segs[i + 1..] {
            let b_end = b.vaddr + b.memsz;
            if a.vaddr < b_end && b.vaddr < a_end {
                return Err(WarmHandoffError::OverlappingVirtualSegments {
                    first: a.index,
                    second: b.index,
                });
            }
        }
    }

    // Verify e_entry lies inside the file-backed bytes of an executable PT_LOAD segment.
    let entry_ok = segs.iter().any(|s| {
        s.flags.execute && s.filesz > 0 && entry_virt >= s.vaddr && entry_virt < s.vaddr + s.filesz
    });
    if !entry_ok {
        return Err(WarmHandoffError::EntryOutsideExecutableSegment { entry_virt });
    }

    let virt_base = page_down(min_vaddr);
    let virt_end = page_up(max_vend).ok_or(WarmHandoffError::SegmentAddressOverflow {
        index: segs[0].index,
    })?;
    let virt_span = virt_end - virt_base;
    if virt_span == 0 || virt_span > MAX_IMAGE_MEMSZ {
        return Err(WarmHandoffError::ImageTooLarge {
            size: virt_span,
            max: MAX_IMAGE_MEMSZ,
        });
    }

    // Determine whether `p_paddr` encodes higher-half/PIE relative addresses or explicit physical ones.
    let paddr_mode = if elf_kind == ElfKind::Pie {
        PaddrMode::Relocatable
    } else {
        let first_high = segs[0].paddr >= HIGHER_HALF_MIN;
        for seg in segs.iter() {
            let seg_high = seg.paddr >= HIGHER_HALF_MIN;
            let seg_low_phys = seg
                .paddr
                .checked_add(seg.memsz)
                .is_some_and(|e| e <= MAX_PHYS_ADDR);
            if first_high {
                if !seg_high {
                    return Err(WarmHandoffError::SegmentInconsistentPaddrSpace {
                        index: seg.index,
                        paddr: seg.paddr,
                    });
                }
            } else if seg_high || !seg_low_phys {
                return Err(WarmHandoffError::SegmentInconsistentPaddrSpace {
                    index: seg.index,
                    paddr: seg.paddr,
                });
            }
        }
        if first_high {
            PaddrMode::Relocatable
        } else {
            PaddrMode::ExplicitPhysical
        }
    };

    let mut min_raw_paddr = u64::MAX;
    let mut max_raw_pend = 0u64;
    for seg in segs.iter() {
        if (seg.vaddr & (PAGE_SIZE - 1)) != (seg.paddr & (PAGE_SIZE - 1)) {
            return Err(WarmHandoffError::SegmentPageOffsetMismatch {
                index: seg.index,
                vaddr: seg.vaddr,
                paddr: seg.paddr,
            });
        }
        min_raw_paddr = min_raw_paddr.min(seg.paddr);
        max_raw_pend = max_raw_pend.max(seg.paddr + seg.memsz);
    }
    let min_raw_paddr_aligned = page_down(min_raw_paddr);
    let max_raw_paddr_aligned =
        page_up(max_raw_pend).ok_or(WarmHandoffError::SegmentAddressOverflow {
            index: segs[0].index,
        })?;
    let phys_span = max_raw_paddr_aligned - min_raw_paddr_aligned;
    if phys_span == 0 || phys_span > MAX_IMAGE_MEMSZ {
        return Err(WarmHandoffError::ImageTooLarge {
            size: phys_span,
            max: MAX_IMAGE_MEMSZ,
        });
    }

    Ok(ParsedElf {
        elf_kind,
        sha256: actual,
        entry_virt,
        virt_base,
        virt_end,
        paddr_mode,
        min_raw_paddr_aligned,
        max_raw_paddr_aligned,
        segment_count: load_count,
        segments: raw_segments,
    })
}

/// Validates a target ELF image and its expected SHA-256 without requiring memory-map placement
/// or allocating on the heap.
pub fn validate_elf_image(
    elf: &[u8],
    expected_sha256: [u8; 32],
) -> Result<ValidatedElfSummary, WarmHandoffError> {
    let parsed = parse_and_verify_elf(elf, expected_sha256, KERNEL_VIRT_BASE)?;
    let segs = &parsed.segments[..parsed.segment_count];
    let image_size = parsed.max_raw_paddr_aligned - parsed.min_raw_paddr_aligned;
    let total_filesz = segs
        .iter()
        .fold(0u64, |acc, s| acc.saturating_add(s.filesz));
    let total_bss_bytes = segs
        .iter()
        .fold(0u64, |acc, s| acc.saturating_add(s.memsz - s.filesz));
    Ok(ValidatedElfSummary {
        elf_kind: parsed.elf_kind,
        sha256: parsed.sha256,
        entry_virt: parsed.entry_virt,
        virt_base: parsed.virt_base,
        virt_end: parsed.virt_end,
        image_size,
        segment_count: parsed.segment_count,
        total_filesz,
        total_bss_bytes,
    })
}

/// Validates a target kernel ELF and writes the overlap-safe relocation copy + BSS zero plan into
/// `plan` using reusable `scratch` buffers with zero steady-state heap allocations.
pub fn plan_warm_handoff_into(
    elf: &[u8],
    expected_sha256: [u8; 32],
    constraints: &HandoffConstraints<'_>,
    scratch: &mut WarmHandoffScratch,
    plan: &mut WarmHandoffPlan,
) -> Result<(), WarmHandoffError> {
    let parsed = parse_and_verify_elf(elf, expected_sha256, constraints.pie_virt_base)?;
    let parsed_segs = &parsed.segments[..parsed.segment_count];

    if constraints.trampoline.is_empty() || constraints.trampoline.end().is_none() {
        return Err(WarmHandoffError::InvalidConstraint {
            reason: "trampoline range must be non-empty and non-overflowing",
        });
    }
    if constraints.boot_info.is_empty() || constraints.boot_info.end().is_none() {
        return Err(WarmHandoffError::InvalidConstraint {
            reason: "boot_info range must be non-empty and non-overflowing",
        });
    }
    if constraints
        .source_phys_base
        .checked_add(elf.len() as u64)
        .is_none()
    {
        return Err(WarmHandoffError::InvalidConstraint {
            reason: "source_phys_base + elf.len() overflows",
        });
    }
    if let Some(target_base) = constraints.target_phys_base {
        if (target_base & (PAGE_SIZE - 1)) != 0 {
            return Err(WarmHandoffError::InvalidConstraint {
                reason: "target_phys_base must be 4 KiB page-aligned",
            });
        }
        if target_base >= MAX_PHYS_ADDR {
            return Err(WarmHandoffError::InvalidConstraint {
                reason: "target_phys_base exceeds 52-bit physical address space",
            });
        }
    }

    let trampoline_aligned =
        constraints
            .trampoline
            .page_aligned()
            .ok_or(WarmHandoffError::InvalidConstraint {
                reason: "trampoline page alignment overflow",
            })?;
    let boot_info_aligned =
        constraints
            .boot_info
            .page_aligned()
            .ok_or(WarmHandoffError::InvalidConstraint {
                reason: "boot_info page alignment overflow",
            })?;
    let framebuffer_aligned = match constraints.framebuffer {
        Some(fb) if !fb.is_empty() => Some(fb.page_aligned().ok_or(
            WarmHandoffError::InvalidConstraint {
                reason: "framebuffer page alignment overflow",
            },
        )?),
        _ => None,
    };

    collect_acpi_hazards_into(constraints, &mut scratch.acpi_hazards)?;
    collect_aligned_ranges_into(
        constraints.reserved_ranges,
        "reserved range overflow",
        &mut scratch.reserved_hazards,
    )?;
    collect_usable_intervals_into(
        constraints.memory_map,
        constraints.min_dest_phys,
        &mut scratch.raw_usable,
        &mut scratch.usable_intervals,
    );

    let image_span = parsed.max_raw_paddr_aligned - parsed.min_raw_paddr_aligned;
    let source_range = PhysRange::new(constraints.source_phys_base, elf.len() as u64)
        .page_aligned()
        .ok_or(WarmHandoffError::InvalidConstraint {
            reason: "source buffer page alignment overflow",
        })?;

    // Resolve destination physical base for each segment.
    let resolved_base: Option<u64> = match (parsed.paddr_mode, constraints.target_phys_base) {
        (PaddrMode::ExplicitPhysical, None) => None,
        (_, Some(explicit)) => Some(explicit),
        (PaddrMode::Relocatable, None) => {
            scratch.forbidden.clear();
            let needed = 3 + scratch.acpi_hazards.len() + scratch.reserved_hazards.len();
            if scratch.forbidden.capacity() < needed {
                scratch.forbidden.reserve(needed);
            }
            scratch.forbidden.push(trampoline_aligned);
            scratch.forbidden.push(boot_info_aligned);
            if let Some(fb) = framebuffer_aligned {
                scratch.forbidden.push(fb);
            }
            scratch.forbidden.extend_from_slice(&scratch.acpi_hazards);
            scratch
                .forbidden
                .extend_from_slice(&scratch.reserved_hazards);

            // Prefer a physical window completely disjoint from the source ELF buffer.
            scratch.forbidden.push(source_range);
            let picked_clean = find_free_window_into(
                &scratch.usable_intervals,
                &scratch.forbidden,
                &mut scratch.blocks,
                image_span,
            );
            scratch.forbidden.pop();
            let picked = picked_clean
                .or_else(|| {
                    find_free_window_into(
                        &scratch.usable_intervals,
                        &scratch.forbidden,
                        &mut scratch.blocks,
                        image_span,
                    )
                })
                .ok_or(WarmHandoffError::NoUsableDestination {
                    required_size: image_span,
                })?;
            Some(picked)
        }
    };

    plan.segments.clear();
    if plan.segments.capacity() < parsed_segs.len() {
        plan.segments.reserve(parsed_segs.len());
    }
    let mut dest_min = u64::MAX;
    let mut dest_max = 0u64;
    for raw in parsed_segs {
        let paddr = match resolved_base {
            Some(base) => base
                .checked_add(raw.paddr - parsed.min_raw_paddr_aligned)
                .ok_or(WarmHandoffError::SegmentAddressOverflow { index: raw.index })?,
            None => raw.paddr,
        };
        let pend = paddr
            .checked_add(raw.memsz)
            .ok_or(WarmHandoffError::SegmentAddressOverflow { index: raw.index })?;
        if pend > MAX_PHYS_ADDR {
            return Err(WarmHandoffError::SegmentAddressOverflow { index: raw.index });
        }
        if (raw.vaddr & (PAGE_SIZE - 1)) != (paddr & (PAGE_SIZE - 1)) {
            return Err(WarmHandoffError::SegmentPageOffsetMismatch {
                index: raw.index,
                vaddr: raw.vaddr,
                paddr,
            });
        }
        dest_min = dest_min.min(paddr);
        dest_max = dest_max.max(pend);
        plan.segments.push(PlannedSegment {
            index: raw.index,
            file_offset: raw.file_offset,
            filesz: raw.filesz,
            memsz: raw.memsz,
            vaddr: raw.vaddr,
            paddr,
            align: raw.align,
            flags: raw.flags,
        });
    }

    // Verify all destination physical segment spans are pairwise disjoint AND check
    // 4 KiB virtual-to-physical page consistency if two segments share a virtual page.
    for i in 0..plan.segments.len() {
        let a = plan.segments[i];
        let a_phys = a
            .phys_range()
            .ok_or(WarmHandoffError::SegmentAddressOverflow { index: a.index })?;
        let a_vpage_start = page_down(a.vaddr);
        let a_vpage_end = page_up(a.vaddr + a.memsz)
            .ok_or(WarmHandoffError::SegmentAddressOverflow { index: a.index })?;
        for &b in &plan.segments[i + 1..] {
            let b_phys = b
                .phys_range()
                .ok_or(WarmHandoffError::SegmentAddressOverflow { index: b.index })?;
            if a_phys.overlaps(b_phys) {
                return Err(WarmHandoffError::OverlappingPhysicalSegments {
                    first: a.index,
                    second: b.index,
                });
            }
            let b_vpage_start = page_down(b.vaddr);
            let b_vpage_end = page_up(b.vaddr + b.memsz)
                .ok_or(WarmHandoffError::SegmentAddressOverflow { index: b.index })?;
            if a_vpage_start < b_vpage_end && b_vpage_start < a_vpage_end {
                let overlap_page = a_vpage_start.max(b_vpage_start);
                let a_delta = a.paddr.wrapping_sub(a.vaddr);
                let b_delta = b.paddr.wrapping_sub(b.vaddr);
                if a_delta != b_delta {
                    return Err(WarmHandoffError::ConflictingVirtualPageMapping {
                        first: a.index,
                        second: b.index,
                        page_vaddr: overlap_page,
                    });
                }
            }
        }
    }

    // Check every segment's page-aligned physical range against hazards BEFORE generic usable RAM.
    for seg in &plan.segments {
        let dest_pages = seg
            .phys_page_range()
            .ok_or(WarmHandoffError::SegmentAddressOverflow { index: seg.index })?;

        if dest_pages.overlaps(trampoline_aligned) {
            return Err(WarmHandoffError::CollidesWithTrampoline {
                segment: seg.index,
                dest: dest_pages,
                trampoline: trampoline_aligned,
            });
        }
        if dest_pages.overlaps(boot_info_aligned) {
            return Err(WarmHandoffError::CollidesWithBootInfo {
                segment: seg.index,
                dest: dest_pages,
                boot_info: boot_info_aligned,
            });
        }
        if let Some(fb) = framebuffer_aligned
            && dest_pages.overlaps(fb)
        {
            return Err(WarmHandoffError::CollidesWithFramebuffer {
                segment: seg.index,
                dest: dest_pages,
                framebuffer: fb,
            });
        }
        for &acpi in &scratch.acpi_hazards {
            if dest_pages.overlaps(acpi) {
                return Err(WarmHandoffError::CollidesWithAcpi {
                    segment: seg.index,
                    dest: dest_pages,
                    acpi,
                });
            }
        }
        for &reserved in &scratch.reserved_hazards {
            if dest_pages.overlaps(reserved) {
                return Err(WarmHandoffError::CollidesWithReserved {
                    segment: seg.index,
                    dest: dest_pages,
                    reserved,
                });
            }
        }
        if dest_pages.start < constraints.min_dest_phys {
            return Err(WarmHandoffError::DestinationBelowMinPhys {
                paddr: dest_pages.start,
                min_phys: constraints.min_dest_phys,
            });
        }
        if !is_covered_by_intervals(dest_pages, &scratch.usable_intervals) {
            return Err(WarmHandoffError::OutsideUsableRam {
                segment: seg.index,
                dest: dest_pages,
            });
        }
    }

    build_overlap_safe_copy_ops_into(
        &plan.segments,
        constraints.source_phys_base,
        &mut plan.copy_ops,
    )?;
    plan.zero_ops.clear();
    for seg in &plan.segments {
        if seg.memsz > seg.filesz {
            plan.zero_ops.push(ZeroOp {
                segment_index: seg.index,
                dst_phys: seg.paddr + seg.filesz,
                len: seg.memsz - seg.filesz,
            });
        }
    }
    plan.zero_ops.sort_unstable_by_key(|op| op.dst_phys);

    let dest_phys_base = page_down(dest_min);
    let dest_phys_end = page_up(dest_max).ok_or(WarmHandoffError::SegmentAddressOverflow {
        index: plan.segments[0].index,
    })?;

    plan.elf_kind = parsed.elf_kind;
    plan.sha256 = parsed.sha256;
    plan.entry_virt = parsed.entry_virt;
    plan.virt_base = parsed.virt_base;
    plan.virt_end = parsed.virt_end;
    plan.dest_phys_base = dest_phys_base;
    plan.dest_phys_end = dest_phys_end;
    plan.image_size = dest_phys_end - dest_phys_base;
    Ok(())
}

// Validates a target kernel ELF against expected SHA-256 and physical memory constraints,
// producing an overlap-safe relocation copy + BSS zero plan.
pub fn plan_warm_handoff(
    elf: &[u8],
    expected_sha256: [u8; 32],
    constraints: &HandoffConstraints<'_>,
) -> Result<WarmHandoffPlan, WarmHandoffError> {
    let mut scratch = WarmHandoffScratch::new();
    let mut plan = WarmHandoffPlan::empty();
    plan_warm_handoff_into(elf, expected_sha256, constraints, &mut scratch, &mut plan)?;
    Ok(plan)
}

fn build_overlap_safe_copy_ops_into(
    segments: &[PlannedSegment],
    source_phys_base: u64,
    out: &mut Vec<CopyOp>,
) -> Result<(), WarmHandoffError> {
    out.clear();
    let mut active_indices = [0usize; MAX_LOAD_SEGMENTS];
    let mut srcs = [PhysRange::new(0, 0); MAX_LOAD_SEGMENTS];
    let mut dsts = [PhysRange::new(0, 0); MAX_LOAD_SEGMENTS];
    let mut n = 0usize;

    for (seg_pos, seg) in segments.iter().enumerate() {
        if seg.filesz == 0 {
            continue;
        }
        if n >= MAX_LOAD_SEGMENTS {
            return Err(WarmHandoffError::TooManyLoadSegments {
                count: n + 1,
                max: MAX_LOAD_SEGMENTS,
            });
        }
        let src_start = source_phys_base
            .checked_add(seg.file_offset)
            .ok_or(WarmHandoffError::SegmentAddressOverflow { index: seg.index })?;
        let src = PhysRange::new(src_start, seg.filesz);
        if src.end().is_none() {
            return Err(WarmHandoffError::SegmentAddressOverflow { index: seg.index });
        }
        active_indices[n] = seg_pos;
        srcs[n] = src;
        dsts[n] = PhysRange::new(seg.paddr, seg.filesz);
        n += 1;
    }
    if n == 0 {
        return Ok(());
    }

    // Dependency graph bitmask: bit `v` in `adj[u]` means copy `u` must finish before `v` starts
    // because `dst[v]` overlaps `src[u]` (writing `v` first would overwrite `u`'s source bytes).
    let mut adj = [0u32; MAX_LOAD_SEGMENTS];
    let mut in_degree = [0u8; MAX_LOAD_SEGMENTS];
    for u in 0..n {
        for v in 0..n {
            if u != v && dsts[v].overlaps(srcs[u]) {
                adj[u] |= 1u32 << v;
                in_degree[v] += 1;
            }
        }
    }

    // Deterministic Kahn topological sort via bitmask scan (always pick lowest ready index).
    let mut ready_mask = 0u32;
    let mut emitted_mask = 0u32;
    for (i, &deg) in in_degree[..n].iter().enumerate() {
        if deg == 0 {
            ready_mask |= 1u32 << i;
        }
    }

    if out.capacity() < n {
        out.reserve(n);
    }
    for _ in 0..n {
        let pending_ready = ready_mask & !emitted_mask;
        if pending_ready == 0 {
            let mut cycle_segments = Vec::with_capacity(n);
            for (i, &seg_idx) in active_indices[..n].iter().enumerate() {
                if (emitted_mask & (1u32 << i)) == 0 {
                    cycle_segments.push(segments[seg_idx].index);
                }
            }
            return Err(WarmHandoffError::RelocationCycle {
                segments: cycle_segments,
            });
        }
        let u = pending_ready.trailing_zeros() as usize;
        emitted_mask |= 1u32 << u;
        let seg = segments[active_indices[u]];
        let src = srcs[u];
        let dst = dsts[u];
        let direction = if dst.start > src.start && dst.start < src.start + src.len {
            CopyDirection::Backward
        } else {
            CopyDirection::Forward
        };
        out.push(CopyOp {
            segment_index: seg.index,
            src_phys: src.start,
            dst_phys: dst.start,
            len: src.len,
            direction,
        });
        let mut neighbors = adj[u];
        while neighbors != 0 {
            let v = neighbors.trailing_zeros() as usize;
            neighbors &= neighbors - 1;
            in_degree[v] -= 1;
            if in_degree[v] == 0 {
                ready_mask |= 1u32 << v;
            }
        }
    }

    Ok(())
}

fn collect_aligned_ranges_into(
    ranges: &[PhysRange],
    err_reason: &'static str,
    out: &mut Vec<PhysRange>,
) -> Result<(), WarmHandoffError> {
    out.clear();
    if out.capacity() < ranges.len() {
        out.reserve(ranges.len());
    }
    for &r in ranges {
        if r.is_empty() {
            continue;
        }
        let aligned = r
            .page_aligned()
            .ok_or(WarmHandoffError::InvalidConstraint { reason: err_reason })?;
        out.push(aligned);
    }
    Ok(())
}

fn collect_acpi_hazards_into(
    constraints: &HandoffConstraints<'_>,
    out: &mut Vec<PhysRange>,
) -> Result<(), WarmHandoffError> {
    collect_aligned_ranges_into(constraints.acpi_ranges, "acpi range overflow", out)?;
    if constraints.acpi_rsdp_phys != 0 {
        let rsdp_page = PhysRange::new(page_down(constraints.acpi_rsdp_phys), PAGE_SIZE);
        if rsdp_page.end().is_none() {
            return Err(WarmHandoffError::InvalidConstraint {
                reason: "acpi_rsdp_phys page overflow",
            });
        }
        out.push(rsdp_page);
    }
    for region in constraints.memory_map {
        if region.kind == MemoryKind::AcpiReclaimable && region.len > 0 {
            let aligned = PhysRange::new(region.start, region.len)
                .page_aligned()
                .ok_or(WarmHandoffError::InvalidConstraint {
                    reason: "ACPI memory map region overflow",
                })?;
            out.push(aligned);
        }
    }
    Ok(())
}

fn collect_usable_intervals_into(
    memory_map: &[MemoryRegion],
    min_phys: u64,
    raw: &mut Vec<(u64, u64)>,
    merged: &mut Vec<PhysRange>,
) {
    raw.clear();
    for r in memory_map {
        if r.kind != MemoryKind::Usable || r.note != 0 || r.len == 0 {
            continue;
        }
        let Some(end) = r.start.checked_add(r.len) else {
            continue;
        };
        let clamped_start = match page_up(r.start.max(min_phys)) {
            Some(s) => s,
            None => continue,
        };
        let clamped_end = page_down(end.min(MAX_PHYS_ADDR));
        if clamped_end > clamped_start {
            raw.push((clamped_start, clamped_end));
        }
    }
    raw.sort_unstable_by_key(|&(s, _)| s);
    merged.clear();
    for &(s, e) in raw.iter() {
        if let Some(last) = merged.last_mut() {
            let last_end = last.start + last.len;
            if s <= last_end {
                let new_end = last_end.max(e);
                last.len = new_end - last.start;
                continue;
            }
        }
        merged.push(PhysRange::new(s, e - s));
    }
}

fn is_covered_by_intervals(target: PhysRange, intervals: &[PhysRange]) -> bool {
    if target.is_empty() {
        return true;
    }
    let Some(target_end) = target.end() else {
        return false;
    };
    intervals
        .iter()
        .any(|iv| iv.start <= target.start && target_end <= iv.start + iv.len)
}

fn find_free_window_into(
    usable: &[PhysRange],
    forbidden: &[PhysRange],
    blocks: &mut Vec<(u64, u64)>,
    required_len: u64,
) -> Option<u64> {
    if required_len == 0 {
        return None;
    }
    blocks.clear();
    for r in forbidden {
        if r.is_empty() {
            continue;
        }
        if let Some(end) = r.end() {
            blocks.push((r.start, end));
        }
    }
    blocks.sort_unstable_by_key(|&(s, _)| s);

    for iv in usable {
        let iv_end = iv.start + iv.len;
        let mut cursor = iv.start;
        for &(bs, be) in blocks.iter() {
            if be <= cursor {
                continue;
            }
            if bs >= iv_end {
                break;
            }
            if bs > cursor && bs - cursor >= required_len {
                return Some(cursor);
            }
            cursor = cursor.max(be);
            if cursor >= iv_end {
                break;
            }
        }
        if cursor < iv_end && iv_end - cursor >= required_len {
            return Some(cursor);
        }
    }
    None
}

/// Splits `MemoryKind::Usable` regions in `base_map` so every range in `claimed_kernel_ranges`
/// becomes `MemoryKind::Kernel` (`note = 0`) in `out`, reusing `scratch` and `out` for zero
/// steady-state heap allocations.
pub fn reserve_regions_in_memory_map_into(
    base_map: &[MemoryRegion],
    claimed_kernel_ranges: &[PhysRange],
    max_regions: usize,
    scratch: &mut WarmHandoffScratch,
    out: &mut Vec<MemoryRegion>,
) -> Result<(), WarmHandoffError> {
    scratch.norm_ranges.clear();
    for &r in claimed_kernel_ranges {
        if r.is_empty() {
            continue;
        }
        let aligned = r
            .page_aligned()
            .ok_or(WarmHandoffError::InvalidConstraint {
                reason: "claimed kernel range overflow",
            })?;
        scratch
            .norm_ranges
            .push((aligned.start, aligned.start + aligned.len));
    }
    scratch.norm_ranges.sort_unstable_by_key(|&(s, _)| s);
    scratch.merged_ranges.clear();
    for &(s, e) in &scratch.norm_ranges {
        if let Some(last) = scratch.merged_ranges.last_mut()
            && s <= last.1
        {
            last.1 = last.1.max(e);
            continue;
        }
        scratch.merged_ranges.push((s, e));
    }

    // Verify every claimed range is completely covered by clean `MemoryKind::Usable` regions.
    collect_usable_intervals_into(
        base_map,
        0,
        &mut scratch.raw_usable,
        &mut scratch.usable_intervals,
    );
    for &(s, e) in &scratch.merged_ranges {
        let target = PhysRange::new(s, e - s);
        if !is_covered_by_intervals(target, &scratch.usable_intervals) {
            return Err(WarmHandoffError::OutsideUsableRam {
                segment: 0,
                dest: target,
            });
        }
    }

    out.clear();
    let est = base_map.len() + scratch.merged_ranges.len() * 2;
    if out.capacity() < est {
        out.reserve(est);
    }
    for &region in base_map {
        if region.kind != MemoryKind::Usable || region.note != 0 || region.len == 0 {
            out.push(region);
            continue;
        }
        let reg_start = region.start;
        let Some(reg_end) = reg_start.checked_add(region.len) else {
            out.push(region);
            continue;
        };
        let mut cursor = reg_start;
        for &(cs, ce) in &scratch.merged_ranges {
            if ce <= cursor {
                continue;
            }
            if cs >= reg_end {
                break;
            }
            let cut_start = cs.max(cursor);
            let cut_end = ce.min(reg_end);
            if cut_start > cursor {
                out.push(MemoryRegion {
                    start: cursor,
                    len: cut_start - cursor,
                    kind: MemoryKind::Usable,
                    note: 0,
                });
            }
            if cut_end > cut_start {
                out.push(MemoryRegion {
                    start: cut_start,
                    len: cut_end - cut_start,
                    kind: MemoryKind::Kernel,
                    note: 0,
                });
            }
            cursor = cut_end;
        }
        if cursor < reg_end {
            out.push(MemoryRegion {
                start: cursor,
                len: reg_end - cursor,
                kind: MemoryKind::Usable,
                note: 0,
            });
        }
    }

    if out.len() > max_regions {
        return Err(WarmHandoffError::MemoryMapOverflow {
            required: out.len(),
            max: max_regions,
        });
    }
    Ok(())
}

// Splits `MemoryKind::Usable` regions in `base_map` so every range in `claimed_kernel_ranges`
// becomes `MemoryKind::Kernel` (`note = 0`) in the outgoing handoff memory map, ensuring the
// next kernel's `mem::init()` never allocates over its own image, page tables, stack, or
// `BootInfoV2` copy.
pub fn reserve_regions_in_memory_map(
    base_map: &[MemoryRegion],
    claimed_kernel_ranges: &[PhysRange],
    max_regions: usize,
) -> Result<Vec<MemoryRegion>, WarmHandoffError> {
    let mut scratch = WarmHandoffScratch::new();
    let mut out = Vec::new();
    reserve_regions_in_memory_map_into(
        base_map,
        claimed_kernel_ranges,
        max_regions,
        &mut scratch,
        &mut out,
    )?;
    Ok(out)
}

// Pure safe simulator of the trampoline's `copy_ops` and `zero_ops` against a flat RAM buffer
// starting at physical address `ram_base`, honoring each `CopyOp`'s exact `Forward`/`Backward`
// byte-copy order so host tests can verify overlap-safe relocations bit-for-bit.
pub fn simulate_relocation(
    ram: &mut [u8],
    ram_base: u64,
    plan: &WarmHandoffPlan,
) -> Result<(), String> {
    let ram_end = ram_base
        .checked_add(ram.len() as u64)
        .ok_or_else(|| String::from("simulated RAM end overflow"))?;
    let to_idx = |addr: u64, len: u64| -> Result<(usize, usize), String> {
        let end = addr
            .checked_add(len)
            .ok_or_else(|| err_sim_range_overflow(addr, len))?;
        if addr < ram_base || end > ram_end {
            return Err(err_sim_range_outside_ram(addr, end, ram_base, ram_end));
        }
        Ok(((addr - ram_base) as usize, len as usize))
    };

    for op in &plan.copy_ops {
        let (src, len) = to_idx(op.src_phys, op.len)?;
        let (dst, _) = to_idx(op.dst_phys, op.len)?;
        match op.direction {
            CopyDirection::Forward => {
                for i in 0..len {
                    ram[dst + i] = ram[src + i];
                }
            }
            CopyDirection::Backward => {
                for i in (0..len).rev() {
                    ram[dst + i] = ram[src + i];
                }
            }
        }
    }

    for op in &plan.zero_ops {
        let (dst, len) = to_idx(op.dst_phys, op.len)?;
        ram[dst..dst + len].fill(0);
    }

    Ok(())
}

#[cold]
#[inline(never)]
fn err_sim_range_overflow(addr: u64, len: u64) -> String {
    let mut out = String::with_capacity(64);
    out.push_str("simulated range ");
    push_hex_u64_prefixed(&mut out, addr);
    out.push('+');
    push_hex_u64_prefixed(&mut out, len);
    out.push_str(" overflow");
    out
}

#[cold]
#[inline(never)]
fn err_sim_range_outside_ram(addr: u64, end: u64, ram_base: u64, ram_end: u64) -> String {
    let mut out = String::with_capacity(112);
    out.push_str("simulated range ");
    push_hex_u64_prefixed(&mut out, addr);
    out.push_str("..");
    push_hex_u64_prefixed(&mut out, end);
    out.push_str(" outside RAM ");
    push_hex_u64_prefixed(&mut out, ram_base);
    out.push_str("..");
    push_hex_u64_prefixed(&mut out, ram_end);
    out
}
