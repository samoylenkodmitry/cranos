//! Disposable CranOS candidate-kernel AMD SVM test-guest planner, ELF64 higher-half loader,
//! 4-level guest page-table builder, and synthetic `BootInfo` emitter.
//!
//! Validates a candidate `x86_64-cranos` higher-half ELF64 image before physical Slot B staging,
//! lays out an isolated guest physical address space (low identity + higher-half kernel + guarded
//! 1 MiB stack + synthetic GOP framebuffer + `BootInfo`), and evaluates exit verdicts cleanly.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::mem::{offset_of, size_of};

use cranos_boot_info::slots::MAX_IMAGE;
use cranos_boot_info::{
    BOOT_INFO_MAGIC, BootInfo, CANDIDATE_GUEST_OK_VMMCALL, CANDIDATE_GUEST_PANIC_VMMCALL,
    CANDIDATE_GUEST_SLOT, FramebufferInfo, KERNEL_STACK_PAGES, KERNEL_STACK_TOP, KERNEL_VIRT_BASE,
    MemoryKind, MemoryRegion, PixelFormat,
};
use sha2::{Digest, Sha256};

const ELF_MAGIC: [u8; 4] = [0x7F, b'E', b'L', b'F'];
const ELFCLASS64: u8 = 2;
const ELFDATA2LSB: u8 = 1;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 0x3E;
const PT_LOAD: u32 = 1;
const PF_X: u32 = 1;

const PAGE_SIZE: u64 = 4096;
const HUGE_2MIB: u64 = 2 << 20;
const PTE_PRESENT: u64 = 1 << 0;
const PTE_WRITABLE: u64 = 1 << 1;
const PTE_HUGE: u64 = 1 << 7;
const PTE_ADDR_MASK: u64 = 0x000F_FFFF_FFFF_F000;

/// Guest physical addresses shared with `svm::run_guest_64_ex`.
pub const PML4_GPA: u64 = 0x0000_2000;
pub const PDPT_LOW_GPA: u64 = 0x0000_3000;
pub const PD_LOW_GPA: u64 = 0x0000_4000;
pub const BOOT_INFO_GPA: u64 = 0x0001_0000;
pub const MEMORY_MAP_GPA: u64 = 0x0001_1000;
pub const FB_GPA: u64 = 0x0002_0000;
pub const FB_WIDTH: u32 = 128;
pub const FB_HEIGHT: u32 = 64;
pub const FB_BYTES: u64 = (FB_WIDTH as u64) * (FB_HEIGHT as u64) * 4;
/// Dedicated 4 KiB page-table pool for higher-half kernel + stack mappings (256 pages = 1 MiB,
/// supporting up to 128 MiB of 4 KiB kernel pages + 1 MiB stack + PDPT/PD tables).
pub const HI_PT_POOL_GPA: u64 = 0x0010_0000;
pub const HI_PT_POOL_PAGES: usize = 256;
/// Backing physical memory for the 1 MiB higher-half kernel stack.
pub const STACK_PHYS_GPA: u64 = 0x0020_0000;
/// Backing physical memory where the validated higher-half kernel ELF image is placed.
pub const KERNEL_PHYS_GPA: u64 = 0x0040_0000;

/// Minimum usable RAM left above the loaded kernel image for the candidate's `mem::init`.
pub const MIN_USABLE_RAM_BYTES: u64 = 48 << 20;
/// Minimum total disposable guest RAM size (MiB).
pub const MIN_GUEST_MEM_MIB: usize = 64;
/// Maximum total disposable guest RAM size (MiB) for candidate testing.
pub const MAX_GUEST_MEM_MIB: usize = 256;

/// Lowest virtual address of the 1 MiB kernel stack (one unmapped guard page sits directly below).
pub const KERNEL_STACK_BOTTOM: u64 = KERNEL_STACK_TOP - KERNEL_STACK_PAGES * PAGE_SIZE;
/// Exclusive upper virtual address ceiling for candidate kernel loadable segments.
pub const KERNEL_VIRT_LIMIT: u64 = KERNEL_STACK_BOTTOM - PAGE_SIZE;

/// AMD SVM exit code constants referenced when classifying candidate verdicts.
pub const VMEXIT_VMMCALL: u64 = 0x81;
pub const VMEXIT_HLT: u64 = 0x78;
pub const VMEXIT_SHUTDOWN: u64 = 0x7F;
pub const VMEXIT_EXCP_DF: u64 = 0x48;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct LoadSegment {
    offset: usize,
    vaddr: u64,
    filesz: usize,
    memsz: usize,
    flags: u32,
}

impl LoadSegment {
    const ZERO: Self = Self {
        offset: 0,
        vaddr: 0,
        filesz: 0,
        memsz: 0,
        flags: 0,
    };
}

/// Zero-allocation validated layout summary produced by [`validate_candidate_kernel`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct KernelGuestSummary {
    pub virt_base: u64,
    pub image_size: usize,
    pub entry_va: u64,
    pub mem_mib: usize,
    pub usable_start_gpa: u64,
    pub usable_bytes: u64,
    pub segment_count: usize,
    pub sha256: [u8; 32],
}

/// Validated load & memory layout plan for a candidate CranOS kernel ELF64 image.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KernelGuestPlan {
    pub virt_base: u64,
    pub image_size: usize,
    pub entry_va: u64,
    pub stack_top_va: u64,
    pub boot_info_gpa: u64,
    pub pml4_gpa: u64,
    pub kernel_phys_gpa: u64,
    pub mem_mib: usize,
    pub usable_start_gpa: u64,
    pub usable_bytes: u64,
    pub sha256: [u8; 32],
    segments: Vec<LoadSegment>,
}

impl KernelGuestPlan {
    /// Creates a reusable empty plan container for [`plan_candidate_kernel_into`].
    pub const fn empty() -> Self {
        Self {
            virt_base: 0,
            image_size: 0,
            entry_va: 0,
            stack_top_va: KERNEL_STACK_TOP - 8,
            boot_info_gpa: BOOT_INFO_GPA,
            pml4_gpa: PML4_GPA,
            kernel_phys_gpa: KERNEL_PHYS_GPA,
            mem_mib: MIN_GUEST_MEM_MIB,
            usable_start_gpa: 0,
            usable_bytes: 0,
            sha256: [0u8; 32],
            segments: Vec::new(),
        }
    }

    /// Formats plan geometry as compact JSON directly into `out` without allocating when `out`
    /// has capacity.
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        let _ = write!(
            out,
            "{{\"virt_base\":{},\"image_size\":{},\"mem_mib\":{},\"segments\":{},\"usable_bytes\":{}}}",
            self.virt_base,
            self.image_size,
            self.mem_mib,
            self.segments.len(),
            self.usable_bytes
        );
    }
}

/// Deterministic pass/fail classification of a disposable CranOS candidate-kernel guest run.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CandidateGuestVerdict {
    Passed { marker_seen: bool },
    Failed { reason: &'static str },
}

fn read_u16_le(buf: &[u8], off: usize) -> Option<u16> {
    let bytes: [u8; 2] = buf.get(off..off + 2)?.try_into().ok()?;
    Some(u16::from_le_bytes(bytes))
}

fn read_u32_le(buf: &[u8], off: usize) -> Option<u32> {
    let bytes: [u8; 4] = buf.get(off..off + 4)?.try_into().ok()?;
    Some(u32::from_le_bytes(bytes))
}

fn read_u64_le(buf: &[u8], off: usize) -> Option<u64> {
    let bytes: [u8; 8] = buf.get(off..off + 8)?.try_into().ok()?;
    Some(u64::from_le_bytes(bytes))
}

fn write_u8(ram: &mut [u8], gpa: u64, v: u8) -> Result<(), &'static str> {
    let idx = usize::try_from(gpa).map_err(|_| "guest address overflow")?;
    *ram.get_mut(idx).ok_or("guest write out of bounds")? = v;
    Ok(())
}

fn write_u32_le(ram: &mut [u8], gpa: u64, v: u32) -> Result<(), &'static str> {
    let idx = usize::try_from(gpa).map_err(|_| "guest address overflow")?;
    let dst = ram
        .get_mut(idx..idx + 4)
        .ok_or("guest u32 write out of bounds")?;
    dst.copy_from_slice(&v.to_le_bytes());
    Ok(())
}

fn write_u64_le(ram: &mut [u8], gpa: u64, v: u64) -> Result<(), &'static str> {
    let idx = usize::try_from(gpa).map_err(|_| "guest address overflow")?;
    let dst = ram
        .get_mut(idx..idx + 8)
        .ok_or("guest u64 write out of bounds")?;
    dst.copy_from_slice(&v.to_le_bytes());
    Ok(())
}

const STACK_SEGMENT_CAP: usize = 32;

fn parse_candidate_segments(
    elf: &[u8],
    mut emit_overflow: Option<&mut Vec<LoadSegment>>,
) -> Result<(KernelGuestSummary, [LoadSegment; STACK_SEGMENT_CAP]), &'static str> {
    if elf.len() < 64 {
        return Err("candidate kernel ELF too small");
    }
    if elf.len() > MAX_IMAGE {
        return Err("candidate kernel ELF exceeds 128 MiB limit");
    }
    if elf[0..4] != ELF_MAGIC || elf[4] != ELFCLASS64 || elf[5] != ELFDATA2LSB {
        return Err("invalid 64-bit little-endian ELF header");
    }
    let e_type = read_u16_le(elf, 16).ok_or("truncated ELF header")?;
    if e_type != ET_EXEC && e_type != ET_DYN {
        return Err("candidate kernel ELF must be ET_EXEC or ET_DYN");
    }
    let e_machine = read_u16_le(elf, 18).ok_or("truncated ELF header")?;
    if e_machine != EM_X86_64 {
        return Err("candidate kernel ELF is not x86_64");
    }
    let entry_va = read_u64_le(elf, 24).ok_or("truncated ELF header")?;
    let phoff = usize::try_from(read_u64_le(elf, 32).ok_or("truncated ELF header")?)
        .map_err(|_| "program header offset overflow")?;
    let phentsize = read_u16_le(elf, 54).ok_or("truncated ELF header")? as usize;
    let phnum = read_u16_le(elf, 56).ok_or("truncated ELF header")? as usize;
    if phentsize < 56 || phnum == 0 || phnum > 128 {
        return Err("invalid ELF program header table");
    }
    let ph_bytes = phentsize
        .checked_mul(phnum)
        .ok_or("program header size overflow")?;
    let ph_end = phoff
        .checked_add(ph_bytes)
        .ok_or("program header range overflow")?;
    if ph_end > elf.len() {
        return Err("truncated ELF program headers");
    }

    let mut stack_segs = [LoadSegment::ZERO; STACK_SEGMENT_CAP];
    let mut seg_count = 0usize;
    if let Some(ref mut v) = emit_overflow {
        v.clear();
    }
    let mut min_va = u64::MAX;
    let mut max_va = 0u64;
    let mut entry_exec = false;

    for i in 0..phnum {
        let base = phoff + i * phentsize;
        let p_type = read_u32_le(elf, base).ok_or("truncated program header")?;
        if p_type != PT_LOAD {
            continue;
        }
        let p_flags = read_u32_le(elf, base + 4).ok_or("truncated program header")?;
        let p_offset = read_u64_le(elf, base + 8).ok_or("truncated program header")?;
        let p_vaddr = read_u64_le(elf, base + 16).ok_or("truncated program header")?;
        let p_filesz = read_u64_le(elf, base + 32).ok_or("truncated program header")?;
        let p_memsz = read_u64_le(elf, base + 40).ok_or("truncated program header")?;

        if p_filesz > p_memsz {
            return Err("ELF segment filesz exceeds memsz");
        }
        if p_memsz == 0 {
            continue;
        }
        let file_end = p_offset
            .checked_add(p_filesz)
            .ok_or("ELF segment file offset overflow")?;
        if file_end > elf.len() as u64 {
            return Err("ELF segment extends past end of file");
        }
        let seg_end = p_vaddr
            .checked_add(p_memsz)
            .ok_or("ELF segment virtual address overflow")?;
        if p_vaddr < KERNEL_VIRT_BASE || seg_end > KERNEL_VIRT_LIMIT {
            return Err("candidate kernel segment outside higher-half kernel range");
        }
        if (p_flags & PF_X) != 0 && (p_vaddr..seg_end).contains(&entry_va) {
            entry_exec = true;
        }
        min_va = min_va.min(p_vaddr);
        max_va = max_va.max(seg_end);
        let seg = LoadSegment {
            offset: usize::try_from(p_offset).map_err(|_| "segment offset overflow")?,
            vaddr: p_vaddr,
            filesz: usize::try_from(p_filesz).map_err(|_| "segment filesz overflow")?,
            memsz: usize::try_from(p_memsz).map_err(|_| "segment memsz overflow")?,
            flags: p_flags,
        };
        if let Some(ref mut vec_out) = emit_overflow {
            vec_out.push(seg);
        } else if seg_count < STACK_SEGMENT_CAP {
            stack_segs[seg_count] = seg;
        } else {
            return Err("candidate kernel exceeds stack segment check limit");
        }
        seg_count += 1;
    }

    if seg_count == 0 {
        return Err("candidate kernel ELF has no PT_LOAD segments");
    }
    if !entry_exec {
        return Err("candidate kernel entry point is outside executable PT_LOAD segments");
    }

    let check_slice: &[LoadSegment] = match emit_overflow {
        Some(ref v) => v.as_slice(),
        None => &stack_segs[..seg_count],
    };
    for i in 0..check_slice.len() {
        let a_start = check_slice[i].vaddr;
        let a_end = a_start + check_slice[i].memsz as u64;
        for b in &check_slice[i + 1..] {
            let b_start = b.vaddr;
            let b_end = b_start + b.memsz as u64;
            if a_start < b_end && b_start < a_end {
                return Err("overlapping PT_LOAD segments in candidate kernel ELF");
            }
        }
    }

    let virt_base = min_va & !(PAGE_SIZE - 1);
    let virt_end = max_va
        .checked_add(PAGE_SIZE - 1)
        .ok_or("kernel image alignment overflow")?
        & !(PAGE_SIZE - 1);
    let image_size_u64 = virt_end - virt_base;
    if image_size_u64 == 0 || image_size_u64 > MAX_IMAGE as u64 {
        return Err("candidate kernel virtual span exceeds 128 MiB limit");
    }
    let image_size = usize::try_from(image_size_u64).map_err(|_| "kernel image size overflow")?;

    let kernel_end_gpa = KERNEL_PHYS_GPA
        .checked_add(image_size_u64)
        .ok_or("kernel physical end overflow")?;
    let usable_start_gpa = (kernel_end_gpa + HUGE_2MIB - 1) & !(HUGE_2MIB - 1);
    let required_bytes = usable_start_gpa
        .checked_add(MIN_USABLE_RAM_BYTES)
        .ok_or("guest RAM size overflow")?;
    let required_mib =
        usize::try_from(required_bytes.div_ceil(1 << 20)).map_err(|_| "guest RAM MiB overflow")?;
    let mem_mib = required_mib.max(MIN_GUEST_MEM_MIB).next_multiple_of(2);
    if mem_mib > MAX_GUEST_MEM_MIB {
        return Err("candidate kernel exceeds disposable test guest RAM budget");
    }
    let total_bytes = (mem_mib as u64) << 20;
    let usable_bytes = total_bytes - usable_start_gpa;

    let mut hasher = Sha256::new();
    hasher.update(elf);
    let mut sha256 = [0u8; 32];
    sha256.copy_from_slice(&hasher.finalize());

    Ok((
        KernelGuestSummary {
            virt_base,
            image_size,
            entry_va,
            mem_mib,
            usable_start_gpa,
            usable_bytes,
            segment_count: seg_count,
            sha256,
        },
        stack_segs,
    ))
}

/// Validates a higher-half x86-64 CranOS candidate kernel ELF on the stack with zero heap
/// allocations.
pub fn validate_candidate_kernel(elf: &[u8]) -> Result<KernelGuestSummary, &'static str> {
    let (summary, _) = parse_candidate_segments(elf, None)?;
    Ok(summary)
}

/// Validates a higher-half x86-64 CranOS candidate kernel ELF into `out`, reusing `out.segments`
/// capacity for zero steady-state heap allocations.
pub fn plan_candidate_kernel_into(
    elf: &[u8],
    out: &mut KernelGuestPlan,
) -> Result<(), &'static str> {
    let (summary, _) = parse_candidate_segments(elf, Some(&mut out.segments))?;
    out.virt_base = summary.virt_base;
    out.image_size = summary.image_size;
    out.entry_va = summary.entry_va;
    out.stack_top_va = KERNEL_STACK_TOP - 8;
    out.boot_info_gpa = BOOT_INFO_GPA;
    out.pml4_gpa = PML4_GPA;
    out.kernel_phys_gpa = KERNEL_PHYS_GPA;
    out.mem_mib = summary.mem_mib;
    out.usable_start_gpa = summary.usable_start_gpa;
    out.usable_bytes = summary.usable_bytes;
    out.sha256 = summary.sha256;
    Ok(())
}

/// Validates a higher-half x86-64 CranOS candidate kernel ELF and computes its disposable guest
/// memory layout without allocating guest RAM yet.
pub fn plan_candidate_kernel(elf: &[u8]) -> Result<KernelGuestPlan, &'static str> {
    let mut plan = KernelGuestPlan::empty();
    plan_candidate_kernel_into(elf, &mut plan)?;
    Ok(plan)
}

struct PtPool {
    next_gpa: u64,
    limit_gpa: u64,
}

impl PtPool {
    const fn new() -> Self {
        Self {
            next_gpa: HI_PT_POOL_GPA,
            limit_gpa: HI_PT_POOL_GPA + (HI_PT_POOL_PAGES as u64) * PAGE_SIZE,
        }
    }

    fn alloc_page(&mut self, ram: &mut [u8]) -> Result<u64, &'static str> {
        if self.next_gpa + PAGE_SIZE > self.limit_gpa {
            return Err("higher-half page-table pool exhausted");
        }
        let gpa = self.next_gpa;
        self.next_gpa += PAGE_SIZE;
        let idx = usize::try_from(gpa).map_err(|_| "page-table GPA overflow")?;
        let slice = ram
            .get_mut(idx..idx + PAGE_SIZE as usize)
            .ok_or("page-table pool out of guest RAM bounds")?;
        slice.fill(0);
        Ok(gpa)
    }
}

fn map_4k_range(
    ram: &mut [u8],
    pool: &mut PtPool,
    pml4_gpa: u64,
    mut va: u64,
    mut pa: u64,
    mut pages: u64,
    flags: u64,
) -> Result<(), &'static str> {
    while pages > 0 {
        let i4 = (va >> 39) & 0x1FF;
        let i3 = (va >> 30) & 0x1FF;
        let i2 = (va >> 21) & 0x1FF;
        let i1 = (va >> 12) & 0x1FF;
        let pdpt_gpa = ensure_table(ram, pool, pml4_gpa + i4 * 8)?;
        let pd_gpa = ensure_table(ram, pool, pdpt_gpa + i3 * 8)?;
        let pt_gpa = ensure_table(ram, pool, pd_gpa + i2 * 8)?;

        let slots_in_pt = 512 - i1;
        let count = pages.min(slots_in_pt) as usize;
        let pt_start = usize::try_from(pt_gpa + i1 * 8).map_err(|_| "PTE GPA overflow")?;
        let pt_end = pt_start + count * 8;
        let pt_slice = ram
            .get_mut(pt_start..pt_end)
            .ok_or("guest PTE range out of bounds")?;
        let (slots, _) = pt_slice.as_chunks_mut::<8>();
        for (idx, slot) in slots.iter_mut().enumerate() {
            let cur_pa = pa + (idx as u64) * PAGE_SIZE;
            *slot = ((cur_pa & PTE_ADDR_MASK) | flags).to_le_bytes();
        }
        let adv = (count as u64) * PAGE_SIZE;
        va += adv;
        pa += adv;
        pages -= count as u64;
    }
    Ok(())
}

fn ensure_table(ram: &mut [u8], pool: &mut PtPool, entry_gpa: u64) -> Result<u64, &'static str> {
    let idx = usize::try_from(entry_gpa).map_err(|_| "PTE GPA overflow")?;
    let existing = read_u64_le(ram, idx).ok_or("PTE read out of bounds")?;
    if (existing & PTE_PRESENT) != 0 {
        if (existing & PTE_HUGE) != 0 {
            return Err("conflicting huge page in higher-half mapping");
        }
        return Ok(existing & PTE_ADDR_MASK);
    }
    let child = pool.alloc_page(ram)?;
    write_u64_le(ram, entry_gpa, child | PTE_PRESENT | PTE_WRITABLE)?;
    Ok(child)
}

fn write_memory_region(
    ram: &mut [u8],
    gpa: u64,
    start: u64,
    len: u64,
    kind: MemoryKind,
) -> Result<(), &'static str> {
    write_u64_le(ram, gpa + offset_of!(MemoryRegion, start) as u64, start)?;
    write_u64_le(ram, gpa + offset_of!(MemoryRegion, len) as u64, len)?;
    write_u32_le(
        ram,
        gpa + offset_of!(MemoryRegion, kind) as u64,
        kind as u32,
    )?;
    write_u32_le(ram, gpa + offset_of!(MemoryRegion, note) as u64, 0)?;
    Ok(())
}

/// Populates a zeroed disposable guest RAM buffer with:
/// 1. 4-level low identity page tables at `PML4_GPA` (`0x2000..`),
/// 2. 4-level higher-half page tables mapping the validated kernel ELF and guarded 1 MiB stack,
/// 3. All ELF `PT_LOAD` segments copied into `KERNEL_PHYS_GPA`,
/// 4. Synthetic `MemoryRegion` table at `MEMORY_MAP_GPA` and `BootInfo` at `BOOT_INFO_GPA`.
pub fn populate_guest_memory(
    plan: &KernelGuestPlan,
    elf: &[u8],
    guest_ram: &mut [u8],
) -> Result<(), &'static str> {
    let required_bytes = plan.mem_mib << 20;
    if guest_ram.len() < required_bytes {
        return Err("disposable guest RAM buffer smaller than plan");
    }

    // 1. Low 2 MiB identity mapping covering all disposable guest RAM.
    let pml4_idx = PML4_GPA as usize;
    guest_ram[pml4_idx..pml4_idx + 4096].fill(0);
    guest_ram[PDPT_LOW_GPA as usize..PDPT_LOW_GPA as usize + 4096].fill(0);
    write_u64_le(
        guest_ram,
        PML4_GPA,
        PDPT_LOW_GPA | PTE_PRESENT | PTE_WRITABLE,
    )?;
    let chunks_2m = required_bytes >> 21;
    let pd_count = chunks_2m.div_ceil(512);
    for pd_i in 0..pd_count {
        let pd_gpa = PD_LOW_GPA + (pd_i as u64) * PAGE_SIZE;
        guest_ram[pd_gpa as usize..pd_gpa as usize + 4096].fill(0);
        write_u64_le(
            guest_ram,
            PDPT_LOW_GPA + (pd_i as u64) * 8,
            pd_gpa | PTE_PRESENT | PTE_WRITABLE,
        )?;
    }
    for i in 0..chunks_2m {
        let pd_off = PD_LOW_GPA + ((i / 512) as u64) * PAGE_SIZE + ((i % 512) as u64) * 8;
        write_u64_le(
            guest_ram,
            pd_off,
            ((i as u64) << 21) | PTE_PRESENT | PTE_WRITABLE | PTE_HUGE,
        )?;
    }

    // 2. Higher-half 4 KiB kernel image and guarded 1 MiB stack mappings under PML4[511].
    let mut pool = PtPool::new();
    let kernel_pages = (plan.image_size as u64) / PAGE_SIZE;
    map_4k_range(
        guest_ram,
        &mut pool,
        PML4_GPA,
        plan.virt_base,
        plan.kernel_phys_gpa,
        kernel_pages,
        PTE_PRESENT | PTE_WRITABLE,
    )?;
    map_4k_range(
        guest_ram,
        &mut pool,
        PML4_GPA,
        KERNEL_STACK_BOTTOM,
        STACK_PHYS_GPA,
        KERNEL_STACK_PAGES,
        PTE_PRESENT | PTE_WRITABLE,
    )?;

    // 3. Copy validated PT_LOAD segments (guest RAM is pre-zeroed; zero full kernel span first).
    let k_start = plan.kernel_phys_gpa as usize;
    let k_end = k_start
        .checked_add(plan.image_size)
        .ok_or("kernel copy range overflow")?;
    guest_ram
        .get_mut(k_start..k_end)
        .ok_or("kernel image exceeds guest RAM")?
        .fill(0);
    for seg in &plan.segments {
        let dst_off = usize::try_from(seg.vaddr - plan.virt_base)
            .map_err(|_| "segment virtual offset overflow")?;
        let dst_start = k_start + dst_off;
        let dst_end = dst_start + seg.filesz;
        let src = elf
            .get(seg.offset..seg.offset + seg.filesz)
            .ok_or("segment source out of ELF bounds")?;
        guest_ram
            .get_mut(dst_start..dst_end)
            .ok_or("segment destination out of guest RAM")?
            .copy_from_slice(src);
    }

    // 4. Write synthetic MemoryRegion table and BootInfo structure.
    let mm_stride = size_of::<MemoryRegion>() as u64;
    let mm_base = MEMORY_MAP_GPA;
    guest_ram[mm_base as usize..mm_base as usize + 4096].fill(0);
    write_memory_region(guest_ram, mm_base, 0, KERNEL_PHYS_GPA, MemoryKind::Reserved)?;
    write_memory_region(
        guest_ram,
        mm_base + mm_stride,
        plan.kernel_phys_gpa,
        plan.image_size as u64,
        MemoryKind::Kernel,
    )?;
    write_memory_region(
        guest_ram,
        mm_base + 2 * mm_stride,
        plan.usable_start_gpa,
        plan.usable_bytes,
        MemoryKind::Usable,
    )?;

    let bi = BOOT_INFO_GPA;
    guest_ram[bi as usize..bi as usize + size_of::<BootInfo>()].fill(0);
    write_u64_le(
        guest_ram,
        bi + offset_of!(BootInfo, magic) as u64,
        BOOT_INFO_MAGIC,
    )?;
    let fb_off = bi + offset_of!(BootInfo, fb) as u64;
    write_u64_le(
        guest_ram,
        fb_off + offset_of!(FramebufferInfo, phys_addr) as u64,
        FB_GPA,
    )?;
    write_u64_le(
        guest_ram,
        fb_off + offset_of!(FramebufferInfo, size) as u64,
        FB_BYTES,
    )?;
    write_u32_le(
        guest_ram,
        fb_off + offset_of!(FramebufferInfo, width) as u64,
        FB_WIDTH,
    )?;
    write_u32_le(
        guest_ram,
        fb_off + offset_of!(FramebufferInfo, height) as u64,
        FB_HEIGHT,
    )?;
    write_u32_le(
        guest_ram,
        fb_off + offset_of!(FramebufferInfo, stride_pixels) as u64,
        FB_WIDTH,
    )?;
    write_u32_le(
        guest_ram,
        fb_off + offset_of!(FramebufferInfo, format) as u64,
        PixelFormat::Bgrx8 as u32,
    )?;
    write_u64_le(
        guest_ram,
        bi + offset_of!(BootInfo, memory_map_ptr) as u64,
        MEMORY_MAP_GPA,
    )?;
    write_u64_le(
        guest_ram,
        bi + offset_of!(BootInfo, memory_map_len) as u64,
        3,
    )?;
    write_u64_le(
        guest_ram,
        bi + offset_of!(BootInfo, kernel_phys_base) as u64,
        plan.kernel_phys_gpa,
    )?;
    write_u64_le(
        guest_ram,
        bi + offset_of!(BootInfo, kernel_size) as u64,
        plan.image_size as u64,
    )?;
    write_u64_le(
        guest_ram,
        bi + offset_of!(BootInfo, pml4_phys_addr) as u64,
        PML4_GPA,
    )?;
    write_u8(
        guest_ram,
        bi + offset_of!(BootInfo, active_slot) as u64,
        CANDIDATE_GUEST_SLOT,
    )?;
    Ok(())
}

/// Pure x86-64 4-level page-table walker for verifying guest virtual-to-physical mappings.
pub fn translate_va(guest_ram: &[u8], pml4_gpa: u64, va: u64) -> Option<u64> {
    let i4 = ((va >> 39) & 0x1FF) as usize;
    let i3 = ((va >> 30) & 0x1FF) as usize;
    let i2 = ((va >> 21) & 0x1FF) as usize;
    let i1 = ((va >> 12) & 0x1FF) as usize;

    let pml4e = read_u64_le(guest_ram, usize::try_from(pml4_gpa).ok()? + i4 * 8)?;
    if (pml4e & PTE_PRESENT) == 0 {
        return None;
    }
    let pdpt_gpa = usize::try_from(pml4e & PTE_ADDR_MASK).ok()?;
    let pdpte = read_u64_le(guest_ram, pdpt_gpa + i3 * 8)?;
    if (pdpte & PTE_PRESENT) == 0 {
        return None;
    }
    if (pdpte & PTE_HUGE) != 0 {
        return Some((pdpte & 0x000F_FFFF_C000_0000) | (va & 0x3FFF_FFFF));
    }
    let pd_gpa = usize::try_from(pdpte & PTE_ADDR_MASK).ok()?;
    let pde = read_u64_le(guest_ram, pd_gpa + i2 * 8)?;
    if (pde & PTE_PRESENT) == 0 {
        return None;
    }
    if (pde & PTE_HUGE) != 0 {
        return Some((pde & 0x000F_FFFF_FFE0_0000) | (va & 0x001F_FFFF));
    }
    let pt_gpa = usize::try_from(pde & PTE_ADDR_MASK).ok()?;
    let pte = read_u64_le(guest_ram, pt_gpa + i1 * 8)?;
    if (pte & PTE_PRESENT) == 0 {
        return None;
    }
    Some((pte & PTE_ADDR_MASK) | (va & 0xFFF))
}

/// Evaluates an AMD SVM candidate-kernel guest exit into a strict pass/fail verdict.
pub fn evaluate_candidate_exit(
    exit_code: u64,
    guest_rax: u64,
    serial: &str,
    hit_exit_limit: bool,
    arena_reclaimed: bool,
) -> CandidateGuestVerdict {
    if !arena_reclaimed {
        return CandidateGuestVerdict::Failed {
            reason: "disposable guest RAM was not fully reclaimed",
        };
    }
    if hit_exit_limit {
        return CandidateGuestVerdict::Failed {
            reason: "candidate kernel exceeded test-guest exit budget",
        };
    }
    match exit_code {
        VMEXIT_VMMCALL if guest_rax == CANDIDATE_GUEST_OK_VMMCALL => {
            CandidateGuestVerdict::Passed {
                marker_seen: serial.contains("[CANDIDATE_GUEST_OK]"),
            }
        }
        VMEXIT_VMMCALL if guest_rax == CANDIDATE_GUEST_PANIC_VMMCALL => {
            CandidateGuestVerdict::Failed {
                reason: "candidate kernel panicked inside disposable test guest",
            }
        }
        VMEXIT_SHUTDOWN => CandidateGuestVerdict::Failed {
            reason: "candidate kernel triple-faulted inside disposable test guest",
        },
        VMEXIT_EXCP_DF => CandidateGuestVerdict::Failed {
            reason: "candidate kernel double-faulted inside disposable test guest",
        },
        VMEXIT_HLT => CandidateGuestVerdict::Failed {
            reason: "candidate kernel halted before signaling guest self-check pass",
        },
        _ => CandidateGuestVerdict::Failed {
            reason: "candidate kernel exited unexpectedly inside disposable test guest",
        },
    }
}
