//! The model grows upwards. Guests occupy disjoint huge pages from the top.
//! Slots also identify private SVM control pages. All offsets are arena-relative.
use core::ops::Range;

/// Guests that can run at the same time: programs, the services of CranOS and one guest for each open
/// USB stick.
pub const SLOTS: usize = 34 + crate::sticks::OPEN;
const PAGE: usize = 2 << 20;
/// Initial guest RAM mapped & zeroed upfront for non-IOMMU demand-paged VMs (128 MiB).
/// Covers Linux bzImage, initramfs, boot params, MP table, early page tables, and early slab
/// in ~4 ms instead of scrubbing multiple GiB upfront.
pub const DEMAND_INIT_MAPPED_BYTES: usize = 128 << 20;

/// Maximum contiguous low guest RAM below the `0xD000_0000` virtual MMIO / ECAM window (3 GiB).
pub const LOW_RAM_MAX_BYTES: u64 = 3072 << 20;
/// Guest physical base of high RAM above the 32-bit MMIO/ECAM hole (4 GiB).
/// Placed well below `VENUS_SHM_GUEST_BASE` (`0x4_0000_0000`, 16 GiB).
pub const HIGH_RAM_GPA_BASE: u64 = 0x1_0000_0000;
/// Maximum guest RAM configurable via `LINUX.CFG` `ram=` (8 GiB: 3 GiB low + 5 GiB high).
pub const MAX_GUEST_RAM_MIB: usize = 8192;
/// Minimum contiguous RAM scrub size (64 MiB) worth offloading onto dedicated APs so BSP stays
/// responsive during boot and desktop frames.
pub const ASYNC_AP_SCRUB_MIN_BYTES: usize = 64 << 20;
/// Incremental slice size (4 MiB) checked between cancellation polls on dedicated scrub APs.
pub const ASYNC_AP_SCRUB_CHUNK_BYTES: usize = 4 << 20;

/// Chooses how many dedicated AP cores should scrub a contiguous guest RAM allocation
/// asynchronously without blocking the bootstrap desktop core (BSP).
///
/// Returns `0` when the host has fewer than 4 physical cores or the allocation is smaller than
/// [`ASYNC_AP_SCRUB_MIN_BYTES`], signaling the caller to use the inline scrub path.
pub const fn plan_async_ap_scrub_workers(phys_cores: usize, total_bytes: usize) -> usize {
    if phys_cores < 4 || total_bytes < ASYNC_AP_SCRUB_MIN_BYTES {
        return 0;
    }
    let half = phys_cores / 2;
    if half < 2 {
        2
    } else if half > 8 {
        8
    } else {
        half
    }
}

/// Partitions a byte slab `[0, slab_len)` into disjoint, 4 KiB-aligned slices across `workers`
/// parallel cores so SMP RAM scrubbing covers every byte exactly once without overlap.
pub const fn scrub_worker_slice(slab_len: usize, worker: usize, workers: usize) -> Range<usize> {
    if workers == 0 || worker >= workers || slab_len == 0 {
        return 0..0;
    }
    if workers == 1 {
        return 0..slab_len;
    }
    let pages = slab_len / 4096;
    if pages == 0 {
        return if worker == 0 { 0..slab_len } else { 0..0 };
    }
    let base_pages = pages / workers;
    let extra = pages % workers;
    let start_page = worker * base_pages + if worker < extra { worker } else { extra };
    let count_pages = base_pages + if worker < extra { 1 } else { 0 };
    let start = start_page * 4096;
    let end = if worker + 1 == workers {
        slab_len
    } else {
        (start_page + count_pages) * 4096
    };
    start..end
}

/// Split x86_64 guest physical memory layout mapping a contiguous host arena allocation across:
/// - Low RAM `[0, low_bytes)` -> backing offset `[0, low_bytes)` (up to 3 GiB, below `0xD000_0000`).
/// - High RAM `[HIGH_RAM_GPA_BASE, HIGH_RAM_GPA_BASE + high_bytes)` -> backing offset `[low_bytes, total)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct GuestRamLayout {
    low_bytes: u64,
    high_bytes: u64,
}

impl GuestRamLayout {
    pub const fn new(size_bytes: usize) -> Self {
        let total = size_bytes as u64;
        if total <= LOW_RAM_MAX_BYTES {
            Self {
                low_bytes: total,
                high_bytes: 0,
            }
        } else {
            Self {
                low_bytes: LOW_RAM_MAX_BYTES,
                high_bytes: total - LOW_RAM_MAX_BYTES,
            }
        }
    }

    pub const fn total_bytes(self) -> u64 {
        self.low_bytes + self.high_bytes
    }

    pub const fn low_bytes(self) -> u64 {
        self.low_bytes
    }

    pub const fn high_bytes(self) -> u64 {
        self.high_bytes
    }

    pub const fn has_high_ram(self) -> bool {
        self.high_bytes > 0
    }

    pub const fn high_gpa_range(self) -> Option<Range<u64>> {
        if self.high_bytes == 0 {
            None
        } else {
            Some(HIGH_RAM_GPA_BASE..(HIGH_RAM_GPA_BASE + self.high_bytes))
        }
    }

    /// Translates a guest physical range `[gpa, gpa + len)` to an offset within the contiguous
    /// backing RAM allocation, rejecting accesses that touch the 32-bit MMIO hole or cross regions.
    pub const fn gpa_to_offset(self, gpa: u64, len: usize) -> Option<usize> {
        let Some(end) = gpa.checked_add(len as u64) else {
            return None;
        };
        if end <= self.low_bytes {
            return Some(gpa as usize);
        }
        if self.high_bytes > 0
            && gpa >= HIGH_RAM_GPA_BASE
            && end <= HIGH_RAM_GPA_BASE + self.high_bytes
        {
            return Some((self.low_bytes + (gpa - HIGH_RAM_GPA_BASE)) as usize);
        }
        None
    }

    /// Translates a guest physical range `[gpa, gpa + len)` to its host virtual/physical address.
    pub const fn host_addr(self, gbase: u64, gpa: u64, len: usize) -> Option<u64> {
        let Some(off) = self.gpa_to_offset(gpa, len) else {
            return None;
        };
        gbase.checked_add(off as u64)
    }

    /// Returns whether `range` intersects either low or high guest RAM.
    pub const fn overlaps_guest_ram(self, range: &Range<u64>) -> bool {
        if range.start >= range.end {
            return false;
        }
        if range.start < self.low_bytes {
            return true;
        }
        self.high_bytes > 0
            && range.start < HIGH_RAM_GPA_BASE + self.high_bytes
            && range.end > HIGH_RAM_GPA_BASE
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Lease {
    index: usize,
    generation: u64,
    start: usize,
    len: usize,
}

impl Lease {
    pub fn slot(self) -> usize {
        self.index
    }
    pub fn offset(self) -> usize {
        self.start
    }
    pub fn bytes(self) -> usize {
        self.len
    }
}

pub struct Arena {
    slots: [Option<Lease>; SLOTS],
    generation: u64,
    quarantined: [bool; SLOTS],
    used_bytes: usize,
}

impl Default for Arena {
    fn default() -> Self {
        Self::new()
    }
}

impl Arena {
    pub const fn new() -> Self {
        Self {
            slots: [None; SLOTS],
            generation: 0,
            quarantined: [false; SLOTS],
            used_bytes: 0,
        }
    }

    pub fn reserve(
        &mut self,
        capacity: usize,
        model: usize,
        bytes: usize,
    ) -> Result<Lease, &'static str> {
        let index = self
            .slots
            .iter()
            .position(Option::is_none)
            .ok_or("no free guest slot")?;
        let short = "insufficient contiguous arena RAM for micro-VM";
        let len = bytes.max(1).div_ceil(PAGE).checked_mul(PAGE).ok_or(short)?;
        let mut occupied = [(0usize, 0usize); SLOTS];
        let mut count = 0usize;
        for s in self.slots.iter().flatten() {
            occupied[count] = (s.start, s.start + s.len);
            count += 1;
        }
        // Sort occupied disjoint leases descending by start address so a single top-down
        // scan finds the highest conflict-free `[start, end)` window without rescanning SLOTS.
        for i in 1..count {
            let cur = occupied[i];
            let mut j = i;
            while j > 0 && occupied[j - 1].0 < cur.0 {
                occupied[j] = occupied[j - 1];
                j -= 1;
            }
            occupied[j] = cur;
        }
        let mut end = capacity & !(PAGE - 1);
        for &(s_start, s_end) in &occupied[..count] {
            let start = end.checked_sub(len).filter(|&s| s >= model).ok_or(short)?;
            if s_end <= start {
                break;
            }
            if s_start < end && start < s_end {
                end = s_start;
            }
        }
        let start = end.checked_sub(len).filter(|&s| s >= model).ok_or(short)?;
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or("guest generation exhausted")?;
        let lease = Lease {
            index,
            generation: self.generation,
            start,
            len,
        };
        self.slots[index] = Some(lease);
        self.used_bytes = self.used_bytes.saturating_add(len);
        Ok(lease)
    }

    pub fn contains(&self, lease: Lease) -> bool {
        self.slots[lease.index] == Some(lease)
    }

    /// A failed DMA detach permanently withholds the pages and their control slot.
    pub fn quarantine(&mut self, lease: Lease) -> bool {
        if !self.contains(lease) {
            return false;
        }
        self.quarantined[lease.index] = true;
        true
    }

    pub fn accessible(&self, lease: Lease) -> bool {
        self.contains(lease) && !self.quarantined[lease.index]
    }

    pub fn release(&mut self, lease: Lease) -> bool {
        if !self.accessible(lease) {
            return false;
        }
        self.slots[lease.index] = None;
        self.used_bytes = self.used_bytes.saturating_sub(lease.len);
        true
    }

    pub fn used(&self) -> usize {
        self.used_bytes
    }

    /// Holes above the lowest guest are available to other guests only.
    pub fn model_limit(&self, capacity: usize) -> usize {
        self.slots
            .iter()
            .flatten()
            .fold(capacity, |limit, s| limit.min(s.start))
    }
}

#[cfg(test)]
#[path = "tests/guest_memory_tests.rs"]
mod tests;
