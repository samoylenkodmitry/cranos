#![forbid(unsafe_code)]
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
    /// Encodes all AMD NPT leaf PTEs/PDEs covered by this span into `out` (appending without
    /// per-page divisions or repeated bounds checks).
    pub fn encode_leaves_into(self, out: &mut Vec<u64>) {
        let count = usize::try_from(self.page_count).unwrap_or(usize::MAX);
        out.reserve(count);
        let step = self.page_size.bytes();
        let mut flags = (1u64 << 0) | (1u64 << 2) | self.memory_type.npt_pat_bits();
        if self.writable {
            flags |= 1 << 1;
        }
        if matches!(self.page_size, NptPageSize::Page2M) {
            flags |= 1 << 7;
        }
        let mut hpa = self.host_hpa;
        for _ in 0..self.page_count {
            out.push((hpa & 0x000F_FFFF_FFFF_F000) | flags);
            hpa += step;
        }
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

impl NptDiff {
    /// Returns `true` when transitioning requires neither unmaps nor new span installations.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.unmap_guest_ranges.is_empty() && self.map_spans.is_empty()
    }
}

impl NptPlan {
    /// Clears spans and trap windows while retaining allocated buffer capacity for reuse.
    #[inline]
    pub fn clear(&mut self) {
        self.spans.clear();
        self.trap_ranges.clear();
    }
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

    /// Rebuilds this NPT plan in place from active PCIe passthrough [`BarMapping`] descriptors
    /// with zero heap allocations once internal buffers have sufficient capacity.
    ///
    /// On validation error `out` is left unchanged.
    pub fn from_bar_mappings_into(bars: &[BarMapping], out: &mut Self) -> Result<(), String> {
        let mut trap_count = 0usize;
        for (i, bar) in bars.iter().enumerate() {
            validate_4k_range("BAR guest", bar.guest_base, bar.size)?;
            validate_4k_range("BAR host", bar.host_base, bar.size)?;
            let bar_end = bar.guest_base + bar.size;
            let bar_range = bar.guest_base..bar_end;
            let host_range = bar.host_base..(bar.host_base + bar.size);
            for prev in &bars[..i] {
                let prev_guest = prev.guest_base..(prev.guest_base + prev.size);
                if ranges_overlap(&prev_guest, &bar_range) {
                    return Err(fmt_range_err(
                        "overlapping BAR guest range ",
                        bar_range.start,
                        bar_range.end,
                        "",
                    ));
                }
                let prev_host = prev.host_base..(prev.host_base + prev.size);
                if ranges_overlap(&prev_host, &host_range) {
                    return Err(fmt_range_err(
                        "overlapping BAR host range ",
                        host_range.start,
                        host_range.end,
                        "",
                    ));
                }
            }
            if let Some(ref trap) = bar.msix_trap_range {
                if trap.is_empty()
                    || !trap.start.is_multiple_of(PAGE_4K)
                    || !trap.end.is_multiple_of(PAGE_4K)
                    || trap.start < bar.guest_base
                    || trap.end > bar_end
                {
                    return Err(fmt_two_ranges_err(
                        "MSI-X trap range ",
                        trap.start,
                        trap.end,
                        " invalid for BAR ",
                        bar.guest_base,
                        bar_end,
                    ));
                }
                trap_count += 1;
            }
        }

        let needed_spans = bars
            .len()
            .saturating_mul(3)
            .saturating_add(trap_count.saturating_mul(3));
        out.spans.clear();
        if out.spans.capacity() < needed_spans {
            out.spans.reserve(needed_spans);
        }
        out.trap_ranges.clear();
        if out.trap_ranges.capacity() < trap_count {
            out.trap_ranges.reserve(trap_count);
        }

        for bar in bars {
            let bar_end = bar.guest_base + bar.size;
            let (memory_type, writable) = if bar.is_rom {
                (NptMemoryType::Uncached, false)
            } else if bar.prefetchable {
                (NptMemoryType::WriteCombining, true)
            } else {
                (NptMemoryType::Uncached, true)
            };

            if let Some(ref trap) = bar.msix_trap_range {
                out.trap_ranges.push(trap.start..trap.end);
                if trap.start > bar.guest_base {
                    let head_len = trap.start - bar.guest_base;
                    decompose_range(
                        bar.guest_base,
                        bar.host_base,
                        head_len,
                        memory_type,
                        writable,
                        |s| out.spans.push(s),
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
                        |s| out.spans.push(s),
                    );
                }
            } else {
                decompose_range(
                    bar.guest_base,
                    bar.host_base,
                    bar.size,
                    memory_type,
                    writable,
                    |s| out.spans.push(s),
                );
            }
        }

        if !out.spans.is_sorted_by_key(|s| s.guest_gpa) {
            out.spans.sort_unstable_by_key(|s| s.guest_gpa);
        }
        if trap_count > 1 && !out.trap_ranges.is_sorted_by_key(|r| r.start) {
            out.trap_ranges.sort_unstable_by_key(|r| r.start);
        }
        if let Err(err) = verify_disjoint(&out.spans, &out.trap_ranges) {
            out.spans.clear();
            out.trap_ranges.clear();
            return Err(err);
        }
        Ok(())
    }

    /// Builds a validated NPT plan from active PCIe passthrough [`BarMapping`] descriptors.
    pub fn from_bar_mappings(bars: &[BarMapping]) -> Result<Self, String> {
        let mut plan = Self::default();
        Self::from_bar_mappings_into(bars, &mut plan)?;
        Ok(plan)
    }

    /// Builds NPT leaf spans for one host-visible Venus [`BlobMapping`] into a fixed-size stack
    /// buffer `[NptSpan; 3]` with zero heap allocations.
    pub fn spans_for_blob_inline(
        slab_hpa_base: u64,
        slab_size: u64,
        blob: &BlobMapping,
    ) -> Result<([NptSpan; 3], usize), String> {
        validate_4k_range("blob slab", slab_hpa_base, slab_size)?;
        validate_4k_range("blob guest", blob.guest_gpa, blob.size)?;
        let service_end = blob
            .service_offset
            .checked_add(blob.size)
            .ok_or_else(|| String::from("blob service_offset + size wraps u64"))?;
        if service_end > slab_size {
            let mut msg = String::with_capacity(96);
            msg.push_str("blob service range ");
            push_hex_u64(&mut msg, blob.service_offset);
            msg.push_str("..");
            push_hex_u64(&mut msg, service_end);
            msg.push_str(" exceeds slab size ");
            push_hex_u64(&mut msg, slab_size);
            return Err(msg);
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
        let placeholder = NptSpan {
            guest_gpa: 0,
            host_hpa: 0,
            page_size: NptPageSize::Page4K,
            page_count: 0,
            memory_type,
            writable: true,
        };
        let mut arr = [placeholder; 3];
        let mut len = 0usize;
        decompose_range(
            blob.guest_gpa,
            host_hpa,
            blob.size,
            memory_type,
            true,
            |span| {
                arr[len] = span;
                len += 1;
            },
        );
        Ok((arr, len))
    }

    /// Writes NPT leaf spans for one host-visible Venus [`BlobMapping`] into `out` with zero heap
    /// allocations once `out` has capacity for at least 3 spans.
    pub fn spans_for_blob_into(
        slab_hpa_base: u64,
        slab_size: u64,
        blob: &BlobMapping,
        out: &mut Vec<NptSpan>,
    ) -> Result<(), String> {
        let (arr, len) = Self::spans_for_blob_inline(slab_hpa_base, slab_size, blob)?;
        out.clear();
        if out.capacity() < len {
            out.reserve(len);
        }
        out.extend_from_slice(&arr[..len]);
        Ok(())
    }

    /// Builds NPT leaf spans for one host-visible Venus [`BlobMapping`] backed by a GPU-service
    /// shared slab covering `[slab_hpa_base, slab_hpa_base + slab_size)`.
    pub fn spans_for_blob(
        slab_hpa_base: u64,
        slab_size: u64,
        blob: &BlobMapping,
    ) -> Result<Vec<NptSpan>, String> {
        let (arr, len) = Self::spans_for_blob_inline(slab_hpa_base, slab_size, blob)?;
        Ok(arr[..len].to_vec())
    }

    /// Computes an ordered transition diff from `previous` to `next` in place inside `out` with
    /// zero heap allocations once `out` has sufficient capacity.
    pub fn diff_into(previous: &Self, next: &Self, out: &mut NptDiff) {
        out.unmap_guest_ranges.clear();
        out.map_spans.clear();

        let prev = previous.spans.as_slice();
        let nxt = next.spans.as_slice();
        let mut pi = 0usize;
        let mut ni = 0usize;

        // Both plans hold strictly ascending, disjoint guest ranges.
        while pi < prev.len() && ni < nxt.len() {
            let p = prev[pi];
            let n = nxt[ni];
            if p.guest_gpa < n.guest_gpa {
                push_coalesced_range(&mut out.unmap_guest_ranges, p.guest_gpa..p.guest_end());
                pi += 1;
            } else if n.guest_gpa < p.guest_gpa {
                out.map_spans.push(n);
                ni += 1;
            } else if p == n {
                pi += 1;
                ni += 1;
            } else {
                push_coalesced_range(&mut out.unmap_guest_ranges, p.guest_gpa..p.guest_end());
                out.map_spans.push(n);
                pi += 1;
                ni += 1;
            }
        }
        while pi < prev.len() {
            let p = prev[pi];
            push_coalesced_range(&mut out.unmap_guest_ranges, p.guest_gpa..p.guest_end());
            pi += 1;
        }
        while ni < nxt.len() {
            out.map_spans.push(nxt[ni]);
            ni += 1;
        }
    }

    /// Computes an ordered transition diff from `previous` to `next`.
    ///
    /// Any guest range removed, resized, relocated to a different host physical address, or
    /// changed in cacheability/writability is placed in `unmap_guest_ranges` so the caller can
    /// clear NPT entries and flush TLBs before installing `map_spans`.
    pub fn diff(previous: &Self, next: &Self) -> NptDiff {
        let mut diff = NptDiff::default();
        Self::diff_into(previous, next, &mut diff);
        diff
    }
    /// Appends a compact JSON summary of this NPT plan into `out` without clearing `out`.
    pub fn append_json_into(&self, out: &mut String) {
        out.push_str("{\"span_count\":");
        push_dec_u64(out, self.spans.len() as u64);
        out.push_str(",\"trap_count\":");
        push_dec_u64(out, self.trap_ranges.len() as u64);
        out.push_str(",\"mapped_bytes\":");
        push_dec_u64(out, self.mapped_bytes());
        out.push('}');
    }

    /// Writes a compact JSON summary of this NPT plan into `out` after clearing it.
    pub fn write_json_into(&self, out: &mut String) {
        out.clear();
        self.append_json_into(out);
    }
}

fn push_dec_u64(out: &mut String, mut v: u64) {
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn push_hex_u64(out: &mut String, mut v: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.push_str("0x");
    if v == 0 {
        out.push('0');
        return;
    }
    let mut buf = [0u8; 16];
    let mut pos = 16usize;
    while v > 0 {
        pos -= 1;
        buf[pos] = HEX[(v & 0xF) as usize];
        v >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

fn fmt_range_err(prefix: &str, start: u64, end: u64, suffix: &str) -> String {
    let mut out = String::with_capacity(prefix.len() + suffix.len() + 40);
    out.push_str(prefix);
    push_hex_u64(&mut out, start);
    out.push_str("..");
    push_hex_u64(&mut out, end);
    out.push_str(suffix);
    out
}

fn fmt_two_ranges_err(
    prefix: &str,
    a_start: u64,
    a_end: u64,
    mid: &str,
    b_start: u64,
    b_end: u64,
) -> String {
    let mut out = String::with_capacity(prefix.len() + mid.len() + 80);
    out.push_str(prefix);
    push_hex_u64(&mut out, a_start);
    out.push_str("..");
    push_hex_u64(&mut out, a_end);
    out.push_str(mid);
    push_hex_u64(&mut out, b_start);
    out.push_str("..");
    push_hex_u64(&mut out, b_end);
    out
}

fn validate_4k_range(label: &str, base: u64, size: u64) -> Result<(), String> {
    if size == 0 || !base.is_multiple_of(PAGE_4K) || !size.is_multiple_of(PAGE_4K) {
        let mut msg = String::with_capacity(label.len() + 88);
        msg.push_str(label);
        msg.push_str(" range base=");
        push_hex_u64(&mut msg, base);
        msg.push_str(" size=");
        push_hex_u64(&mut msg, size);
        msg.push_str(" must be non-zero and 4 KiB aligned");
        return Err(msg);
    }
    let Some(end) = base.checked_add(size) else {
        let mut msg = String::with_capacity(label.len() + 64);
        msg.push_str(label);
        msg.push_str(" range base=");
        push_hex_u64(&mut msg, base);
        msg.push_str(" + size=");
        push_hex_u64(&mut msg, size);
        msg.push_str(" wraps u64");
        return Err(msg);
    };
    if end > MAX_PHYS_ADDR {
        let mut msg = String::with_capacity(label.len() + 88);
        msg.push_str(label);
        msg.push_str(" range ");
        push_hex_u64(&mut msg, base);
        msg.push_str("..");
        push_hex_u64(&mut msg, end);
        msg.push_str(" exceeds 52-bit x86-64 physical limit");
        return Err(msg);
    }
    Ok(())
}

fn decompose_range(
    mut guest: u64,
    mut host: u64,
    mut rem: u64,
    memory_type: NptMemoryType,
    writable: bool,
    mut emit: impl FnMut(NptSpan),
) {
    let can_use_2m = (guest & (PAGE_2M - 1)) == (host & (PAGE_2M - 1));
    if !can_use_2m {
        emit(NptSpan {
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
        emit(NptSpan {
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
        emit(NptSpan {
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
        emit(NptSpan {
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
            return Err(fmt_two_ranges_err(
                "internal NPT overlap ",
                pair[0].guest_gpa,
                pair[0].guest_end(),
                " vs ",
                pair[1].guest_gpa,
                pair[1].guest_end(),
            ));
        }
    }
    if traps.is_empty() || spans.is_empty() {
        return Ok(());
    }
    // Both `spans` and `traps` are sorted ascending; verify disjointness in O(S + T).
    let mut si = 0usize;
    let mut ti = 0usize;
    while si < spans.len() && ti < traps.len() {
        let s = &spans[si];
        let s_end = s.guest_end();
        let trap = &traps[ti];
        if s_end <= trap.start {
            si += 1;
        } else if trap.end <= s.guest_gpa {
            ti += 1;
        } else {
            return Err(fmt_two_ranges_err(
                "NPT span ",
                s.guest_gpa,
                s_end,
                " overlaps trap ",
                trap.start,
                trap.end,
            ));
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
