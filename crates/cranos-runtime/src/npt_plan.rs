//! Hardware-independent AMD NPT (`Nested Page Table`) page-span decomposer and transition differ
//! for PCIe passthrough BARs (Milestone 2b) and VirtIO-GPU host-visible Venus blobs (Milestone 4b).
//!
//! Responsibilities:
//! - Validates 4 KiB NPT granularity (rejecting sub-4 KiB pass-through BARs that would expose
//!   adjacent host MMIO pages), alignment, and non-wrapping guest/host ranges.
//! - Carves exact 4 KiB-aligned MSI-X table trap holes out of BAR mappings so guest accesses to
//!   the MSI-X table trigger `VMEXIT_NPF` while the rest of the BAR passes through natively.
//! - Decomposes mapped intervals into minimal aligned 2 MiB huge pages + 4 KiB head/tail pages
//!   (falling back to 4 KiB pages whenever guest and host offsets differ modulo 2 MiB).
//! - Assigns exact AMD NPT cache-attribute bits matching CranOS's `IA32_PAT` layout (`PAT0=WB`,
//!   `PAT1=WC`, `PAT3=UC`) and marks Expansion ROM BARs read-only.
//! - Computes deterministic [`NptDiff`] transitions so the hypervisor always unmaps and flushes
//!   stale NPT entries before installing new or relocated mappings.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::ops::Range;

use crate::gpu_service::{BlobCacheMode, BlobMapping};
use crate::pci_passthrough::BarMapping;

/// 4 KiB base NPT page size.
pub const PAGE_4K: u64 = 4096;
/// 2 MiB huge NPT page size.
pub const PAGE_2M: u64 = 2 << 20;
/// Architectural x86-64 52-bit physical address limit for AMD NPT entries.
pub const MAX_PHYS_ADDR: u64 = 1u64 << 52;

/// AMD NPT page size for one contiguous span.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NptPageSize {
    Page4K,
    Page2M,
}

impl NptPageSize {
    /// Page size in bytes (`4096` or `2 MiB`).
    pub const fn bytes(self) -> u64 {
        match self {
            Self::Page4K => PAGE_4K,
            Self::Page2M => PAGE_2M,
        }
    }
}

/// Host NPT memory type aligned with CranOS's `IA32_PAT` (`0x0007_0106_0007_0106`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NptMemoryType {
    /// `PAT0` (`PCD=0, PWT=0`): Write-Back.
    WriteBack,
    /// `PAT1` (`PCD=0, PWT=1`): Write-Combining (prefetchable VRAM BARs / WC blobs).
    WriteCombining,
    /// `PAT3` (`PCD=1, PWT=1`): Strong Uncached (MMIO control BARs / ROM / UC blobs).
    Uncached,
}

impl NptMemoryType {
    /// Returns the `{PCD, PWT}` bits (`bit 4`, `bit 3`) for AMD NPT leaf PTEs/PDEs.
    pub const fn npt_pat_bits(self) -> u64 {
        match self {
            Self::WriteBack => 0,
            Self::WriteCombining => 1 << 3,
            Self::Uncached => (1 << 3) | (1 << 4),
        }
    }
}

/// One contiguous, identically-attributed run of NPT leaf mappings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NptSpan {
    pub guest_gpa: u64,
    pub host_hpa: u64,
    pub page_size: NptPageSize,
    pub page_count: u64,
    pub memory_type: NptMemoryType,
    pub writable: bool,
}

impl NptSpan {
    /// Total byte length covered by this span.
    pub const fn byte_len(self) -> u64 {
        self.page_count * self.page_size.bytes()
    }

    /// Exclusive guest physical end address.
    pub const fn guest_end(self) -> u64 {
        self.guest_gpa + self.byte_len()
    }

    /// Exclusive host physical end address.
    pub const fn host_end(self) -> u64 {
        self.host_hpa + self.byte_len()
    }

    /// Encodes the AMD NPT leaf PTE/PDE flags for page `page_index` inside this span.
    ///
    /// Includes Present (`bit 0`), User (`bit 2`, required by AMD NPT for all guest accesses),
    /// optional Writable (`bit 1`), `PS` (`bit 7`) for 2 MiB PDEs, and `IA32_PAT` bits.
    pub const fn leaf_entry(self, page_index: u64) -> Option<u64> {
        if page_index >= self.page_count {
            return None;
        }
        let hpa = self.host_hpa + page_index * self.page_size.bytes();
        let mut flags = (1u64 << 0) | (1u64 << 2) | self.memory_type.npt_pat_bits();
        if self.writable {
            flags |= 1 << 1;
        }
        if matches!(self.page_size, NptPageSize::Page2M) {
            flags |= 1 << 7;
        }
        Some((hpa & 0x000F_FFFF_FFFF_F000) | flags)
    }
}

/// Complete, sorted, non-overlapping NPT mapping plan for a guest's MMIO BARs and/or blobs.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NptPlan {
    spans: Vec<NptSpan>,
    trap_ranges: Vec<Range<u64>>,
}

/// Ordered NPT transition diff: unmap and flush `unmap_guest_ranges` before installing `map_spans`.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct NptDiff {
    pub unmap_guest_ranges: Vec<Range<u64>>,
    pub map_spans: Vec<NptSpan>,
}

impl NptPlan {
    /// Returns the sorted, non-overlapping NPT leaf spans to install.
    pub fn spans(&self) -> &[NptSpan] {
        &self.spans
    }

    /// Returns the sorted 4 KiB-aligned guest physical trap windows (for example MSI-X tables)
    /// intentionally left unmapped in NPT.
    pub fn trap_ranges(&self) -> &[Range<u64>] {
        &self.trap_ranges
    }

    /// Total mapped bytes across all spans.
    pub fn mapped_bytes(&self) -> u64 {
        self.spans.iter().map(|s| s.byte_len()).sum()
    }

    /// Builds a validated NPT plan from active PCIe passthrough [`BarMapping`] descriptors.
    pub fn from_bar_mappings(bars: &[BarMapping]) -> Result<Self, String> {
        let mut spans = Vec::new();
        let mut trap_ranges = Vec::new();
        let mut guest_ranges: Vec<Range<u64>> = Vec::with_capacity(bars.len());
        let mut host_ranges: Vec<Range<u64>> = Vec::with_capacity(bars.len());

        for bar in bars {
            validate_4k_range("BAR guest", bar.guest_base, bar.size)?;
            validate_4k_range("BAR host", bar.host_base, bar.size)?;
            let bar_end = bar.guest_base + bar.size;
            let bar_range = bar.guest_base..bar_end;
            if guest_ranges.iter().any(|prev| ranges_overlap(prev, &bar_range)) {
                return Err(format!(
                    "overlapping BAR guest range {:#x}..{:#x}",
                    bar_range.start, bar_range.end
                ));
            }
            let host_range = bar.host_base..(bar.host_base + bar.size);
            if host_ranges.iter().any(|prev| ranges_overlap(prev, &host_range)) {
                return Err(format!(
                    "overlapping BAR host range {:#x}..{:#x}",
                    host_range.start, host_range.end
                ));
            }
            guest_ranges.push(bar_range);
            host_ranges.push(host_range);

            let (memory_type, writable) = if bar.is_rom {
                (NptMemoryType::Uncached, false)
            } else if bar.prefetchable {
                (NptMemoryType::WriteCombining, true)
            } else {
                (NptMemoryType::Uncached, true)
            };

            if let Some(ref trap) = bar.msix_trap_range {
                if trap.is_empty()
                    || !trap.start.is_multiple_of(PAGE_4K)
                    || !trap.end.is_multiple_of(PAGE_4K)
                    || trap.start < bar.guest_base
                    || trap.end > bar_end
                {
                    return Err(format!(
                        "MSI-X trap range {:#x}..{:#x} invalid for BAR {:#x}..{:#x}",
                        trap.start, trap.end, bar.guest_base, bar_end
                    ));
                }
                trap_ranges.push(trap.clone());
                if trap.start > bar.guest_base {
                    let head_len = trap.start - bar.guest_base;
                    decompose_range(
                        bar.guest_base,
                        bar.host_base,
                        head_len,
                        memory_type,
                        writable,
                        &mut spans,
                    );
                }
                if trap.end < bar_end {
                    let tail_off = trap.end - bar.guest_base;
                    let tail_len = bar_end - trap.end;
                    decompose_range(
                        trap.end,
                        bar.host_base + tail_off,
                        tail_len,
                        memory_type,
                        writable,
                        &mut spans,
                    );
                }
            } else {
                decompose_range(
                    bar.guest_base,
                    bar.host_base,
                    bar.size,
                    memory_type,
                    writable,
                    &mut spans,
                );
            }
        }

        spans.sort_by_key(|s| s.guest_gpa);
        trap_ranges.sort_by_key(|r| r.start);
        verify_disjoint(&spans, &trap_ranges)?;
        Ok(Self { spans, trap_ranges })
    }

    /// Builds NPT leaf spans for one host-visible Venus [`BlobMapping`] backed by a GPU-service
    /// shared slab covering `[slab_hpa_base, slab_hpa_base + slab_size)`.
    pub fn spans_for_blob(
        slab_hpa_base: u64,
        slab_size: u64,
        blob: &BlobMapping,
    ) -> Result<Vec<NptSpan>, String> {
        validate_4k_range("blob slab", slab_hpa_base, slab_size)?;
        validate_4k_range("blob guest", blob.guest_gpa, blob.size)?;
        let service_end = blob
            .service_offset
            .checked_add(blob.size)
            .ok_or_else(|| String::from("blob service_offset + size wraps u64"))?;
        if service_end > slab_size {
            return Err(format!(
                "blob service range {:#x}..{:#x} exceeds slab size {slab_size:#x}",
                blob.service_offset, service_end
            ));
        }
        let host_hpa = slab_hpa_base
            .checked_add(blob.service_offset)
            .ok_or_else(|| String::from("slab HPA + service_offset wraps u64"))?;
        validate_4k_range("blob host", host_hpa, blob.size)?;
        let memory_type = match blob.cache_mode {
            BlobCacheMode::Cached => NptMemoryType::WriteBack,
            BlobCacheMode::Uncached => NptMemoryType::Uncached,
            BlobCacheMode::WriteCombining => NptMemoryType::WriteCombining,
        };
        let mut spans = Vec::new();
        decompose_range(blob.guest_gpa, host_hpa, blob.size, memory_type, true, &mut spans);
        Ok(spans)
    }

    /// Computes an ordered transition diff from `previous` to `next`.
    ///
    /// Any guest range removed, resized, relocated to a different host physical address, or
    /// changed in cacheability/writability is placed in `unmap_guest_ranges` so the caller can
    /// clear NPT entries and flush TLBs before installing `map_spans`.
    pub fn diff(previous: &Self, next: &Self) -> NptDiff {
        let mut unmap_guest_ranges: Vec<Range<u64>> = Vec::new();
        let mut map_spans: Vec<NptSpan> = Vec::new();

        for prev in &previous.spans {
            if !next.spans.contains(prev) {
                push_coalesced_range(&mut unmap_guest_ranges, prev.guest_gpa..prev.guest_end());
            }
        }
        for span in &next.spans {
            if !previous.spans.contains(span) {
                map_spans.push(*span);
            }
        }

        NptDiff {
            unmap_guest_ranges,
            map_spans,
        }
    }
}

fn validate_4k_range(label: &str, base: u64, size: u64) -> Result<(), String> {
    if size == 0 || !base.is_multiple_of(PAGE_4K) || !size.is_multiple_of(PAGE_4K) {
        return Err(format!(
            "{label} range base={base:#x} size={size:#x} must be non-zero and 4 KiB aligned"
        ));
    }
    let end = base
        .checked_add(size)
        .ok_or_else(|| format!("{label} range base={base:#x} + size={size:#x} wraps u64"))?;
    if end > MAX_PHYS_ADDR {
        return Err(format!(
            "{label} range {base:#x}..{end:#x} exceeds 52-bit x86-64 physical limit"
        ));
    }
    Ok(())
}

fn decompose_range(
    mut guest: u64,
    mut host: u64,
    mut rem: u64,
    memory_type: NptMemoryType,
    writable: bool,
    out: &mut Vec<NptSpan>,
) {
    let can_use_2m = (guest & (PAGE_2M - 1)) == (host & (PAGE_2M - 1));
    if !can_use_2m {
        out.push(NptSpan {
            guest_gpa: guest,
            host_hpa: host,
            page_size: NptPageSize::Page4K,
            page_count: rem / PAGE_4K,
            memory_type,
            writable,
        });
        return;
    }

    let head_misalign = guest & (PAGE_2M - 1);
    if head_misalign != 0 {
        let to_next_2m = PAGE_2M - head_misalign;
        let head = rem.min(to_next_2m);
        out.push(NptSpan {
            guest_gpa: guest,
            host_hpa: host,
            page_size: NptPageSize::Page4K,
            page_count: head / PAGE_4K,
            memory_type,
            writable,
        });
        guest += head;
        host += head;
        rem -= head;
    }

    let huge_pages = rem / PAGE_2M;
    if huge_pages > 0 {
        let huge_bytes = huge_pages * PAGE_2M;
        out.push(NptSpan {
            guest_gpa: guest,
            host_hpa: host,
            page_size: NptPageSize::Page2M,
            page_count: huge_pages,
            memory_type,
            writable,
        });
        guest += huge_bytes;
        host += huge_bytes;
        rem -= huge_bytes;
    }

    if rem > 0 {
        out.push(NptSpan {
            guest_gpa: guest,
            host_hpa: host,
            page_size: NptPageSize::Page4K,
            page_count: rem / PAGE_4K,
            memory_type,
            writable,
        });
    }
}

fn verify_disjoint(spans: &[NptSpan], traps: &[Range<u64>]) -> Result<(), String> {
    for pair in spans.windows(2) {
        if pair[0].guest_end() > pair[1].guest_gpa {
            return Err(format!(
                "internal NPT overlap {:#x}..{:#x} vs {:#x}..{:#x}",
                pair[0].guest_gpa,
                pair[0].guest_end(),
                pair[1].guest_gpa,
                pair[1].guest_end()
            ));
        }
    }
    for span in spans {
        let r = span.guest_gpa..span.guest_end();
        for trap in traps {
            if ranges_overlap(&r, trap) {
                return Err(format!(
                    "NPT span {:#x}..{:#x} overlaps trap {:#x}..{:#x}",
                    r.start, r.end, trap.start, trap.end
                ));
            }
        }
    }
    Ok(())
}

fn push_coalesced_range(out: &mut Vec<Range<u64>>, range: Range<u64>) {
    if let Some(last) = out.last_mut()
        && last.end == range.start
    {
        last.end = range.end;
        return;
    }
    out.push(range);
}

fn ranges_overlap(a: &Range<u64>, b: &Range<u64>) -> bool {
    a.start < b.end && b.start < a.end
}
