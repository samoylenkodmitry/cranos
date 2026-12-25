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
        let mut end = capacity & !(PAGE - 1);
        // A collision excludes everything above the lowest intersecting start.
        // Recheck the new candidate because a hole may be smaller than len.
        loop {
            let start = end.checked_sub(len).filter(|&s| s >= model).ok_or(short)?;
            let collision = self
                .slots
                .iter()
                .flatten()
                .filter(|s| s.start < end && start < s.start + s.len)
                .map(|s| s.start)
                .min();
            if let Some(next) = collision {
                end = next;
                continue;
            }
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
            return Ok(lease);
        }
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
        true
    }

    pub fn used(&self) -> usize {
        self.slots.iter().flatten().map(|s| s.len).sum()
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
mod tests {
    use super::*;

    #[test]
    fn out_of_order_release_and_stale_cleanup() {
        let mut a = Arena::new();
        let mut reserve = |n| a.reserve(16 * PAGE, 2 * PAGE, n).unwrap();
        let service = reserve(PAGE + 1);
        let first = reserve(4 * PAGE);
        let second = reserve(6 * PAGE);
        assert_eq!(
            (service.offset(), first.offset(), second.offset()),
            (14 * PAGE, 10 * PAGE, 4 * PAGE)
        );
        assert!(a.release(first));
        assert_eq!(a.used(), 8 * PAGE);
        assert_eq!(a.model_limit(16 * PAGE), 4 * PAGE);
        assert!(a.reserve(16 * PAGE, 2 * PAGE, 5 * PAGE).is_err());
        let next = a.reserve(16 * PAGE, 2 * PAGE, 4 * PAGE).unwrap();
        assert_eq!((next.slot(), next.offset()), (first.slot(), first.offset()));
        assert!(!a.accessible(first));
        assert!(!a.release(first));
        assert!(!a.quarantine(first));
        assert!(a.contains(next));
        for lease in [second, service, next] {
            assert!(a.release(lease));
        }
        assert_eq!(a.used(), 0);
    }

    #[test]
    fn failed_dma_detach_prevents_guest_and_model_reuse() {
        let mut a = Arena::new();
        let lease = a.reserve(4 * PAGE, 1, 3 * PAGE).unwrap();
        assert!(a.accessible(lease));
        assert!(a.quarantine(lease));
        assert!(!a.accessible(lease));
        assert!(!a.release(lease));
        assert_eq!(a.model_limit(4 * PAGE), PAGE);
        assert!(a.reserve(4 * PAGE, 1, PAGE).is_err());
        assert_ne!(a.reserve(4 * PAGE, 0, PAGE).unwrap().slot(), lease.slot());
    }

    #[test]
    fn bounded_slots_alignment_and_overflow() {
        let mut a = Arena::new();
        assert!(a.reserve(2 * PAGE - 1, 1, 1).is_err());
        assert!(a.reserve(usize::MAX, 0, usize::MAX).is_err());
        let cap = (SLOTS + 1) * PAGE;
        for _ in 0..SLOTS {
            assert_eq!(a.reserve(cap, 0, 0).unwrap().bytes(), PAGE);
        }
        assert!(a.reserve(cap, 0, 1).is_err());
    }

    #[test]
    fn guest_ram_layout_splits_above_3gib_without_crossing_mmio_hole() {
        let small = GuestRamLayout::new(3072 << 20);
        assert_eq!(small.low_bytes(), LOW_RAM_MAX_BYTES);
        assert_eq!(small.high_bytes(), 0);
        assert!(!small.has_high_ram());
        assert_eq!(small.high_gpa_range(), None);
        assert_eq!(small.gpa_to_offset(0xBFF0_0000, 0x10_0000), Some(0xBFF0_0000));
        assert_eq!(small.gpa_to_offset(0xC000_0000, 4096), None);
        assert_eq!(small.gpa_to_offset(HIGH_RAM_GPA_BASE, 4096), None);

        let large = GuestRamLayout::new(6144 << 20);
        assert_eq!(large.low_bytes(), LOW_RAM_MAX_BYTES);
        assert_eq!(large.high_bytes(), 3072 << 20);
        assert!(large.has_high_ram());
        assert_eq!(
            large.high_gpa_range(),
            Some(HIGH_RAM_GPA_BASE..(HIGH_RAM_GPA_BASE + (3072 << 20)))
        );
        // Low RAM maps 1:1.
        assert_eq!(large.gpa_to_offset(0x0010_0000, 4096), Some(0x0010_0000));
        // 32-bit MMIO hole [3 GiB, 4 GiB) is rejected.
        assert_eq!(large.gpa_to_offset(0xC000_0000, 4096), None);
        assert_eq!(large.gpa_to_offset(0xD000_0000, 4096), None);
        assert_eq!(large.gpa_to_offset(0xFFFF_F000, 4096), None);
        // Boundary-crossing range at top of low RAM is rejected.
        assert_eq!(large.gpa_to_offset(0xBFFF_F000, 8192), None);
        // High RAM [4 GiB, 7 GiB) maps immediately after low_bytes in the contiguous backing arena.
        assert_eq!(
            large.gpa_to_offset(HIGH_RAM_GPA_BASE, 4096),
            Some(LOW_RAM_MAX_BYTES as usize)
        );
        assert_eq!(
            large.gpa_to_offset(HIGH_RAM_GPA_BASE + (3072 << 20) - 4096, 4096),
            Some((6144 << 20) - 4096)
        );
        assert_eq!(large.gpa_to_offset(HIGH_RAM_GPA_BASE + (3072 << 20), 4096), None);
        assert_eq!(large.gpa_to_offset(u64::MAX - 16, 64), None);

        // NPT overlap protection covers both low and high RAM but leaves MMIO hole and 16 GiB SHM free.
        assert!(large.overlaps_guest_ram(&(0x1000..0x2000)));
        assert!(!large.overlaps_guest_ram(&(0xC000_0000..0x1_0000_0000)));
        assert!(large.overlaps_guest_ram(&(0xF000_0000..0x1_0000_1000)));
        assert!(large.overlaps_guest_ram(&(HIGH_RAM_GPA_BASE..HIGH_RAM_GPA_BASE + 4096)));
        assert!(!large.overlaps_guest_ram(&(0x4_0000_0000..0x5_0000_0000)));
    }

    #[test]
    fn scrub_worker_slice_partitions_every_byte_disjointly_across_cores() {
        for &(slab_len, workers) in &[
            (64 << 20, 8),
            (64 << 20, 7),
            ((8 << 20) + 123, 3),
            (4096, 8),
            (512, 4),
            (0, 4),
            (64 << 20, 1),
        ] {
            let mut covered = 0usize;
            for w in 0..workers {
                let r = scrub_worker_slice(slab_len, w, workers);
                assert!(r.start <= r.end && r.end <= slab_len, "{slab_len}/{workers}/{w}: {r:?}");
                if !r.is_empty() {
                    assert_eq!(r.start, covered, "gap or overlap at {slab_len}/{workers}/{w}");
                    if r.end < slab_len {
                        assert_eq!(r.end % 4096, 0, "interior boundary must stay page aligned");
                    }
                    covered = r.end;
                }
            }
            assert_eq!(covered, slab_len, "missing tail bytes for {slab_len}/{workers}");
        }
    }
}
