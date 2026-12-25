//! Unified 2 MiB physical frame pool and dynamic guest resource sizing.
//!
//! Coexists safely on CranOS's physical `MODEL_ARENA`:
//! - GGUF models and dense KV caches grow upward from offset `0`.
//! - IOMMU passthrough VMs reserve contiguous top-down [`ContiguousLease`] ranges.
//! - Demand-paged VMs allocate individual 2 MiB physical frames top-down on `VMEXIT_NPF`
//!   and immediately return reclaimed frames via `virtio-balloon` free-page reporting or teardown.
//! - Failed DMA teardown permanently quarantines the affected frames so neither models nor
//!   future guests can ever touch them.
//! - A frame with a faulty page is [`FrameState::Bad`]. Nobody gets it. Models then use the larger
//!   side of it, and guests use both sides.

use alloc::vec;
use alloc::vec::Vec;

use crate::guest_memory::{MAX_GUEST_RAM_MIB, SLOTS};

/// Physical frame granule managed by [`FramePool`] (matches AMD NPT 2 MiB huge pages).
pub const FRAME_2M: usize = 2 << 20;

/// Unique owner token for a demand-paged VM's sparse 2 MiB frames.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SparseVmId(pub u64);

/// Contiguous reservation lease for IOMMU passthrough or legacy linear-backing VMs.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContiguousLease {
    slot: usize,
    generation: u64,
    first_frame: usize,
    frame_count: usize,
}

impl ContiguousLease {
    pub const fn slot(self) -> usize {
        self.slot
    }

    pub const fn offset(self) -> usize {
        self.first_frame * FRAME_2M
    }

    pub const fn bytes(self) -> usize {
        self.frame_count * FRAME_2M
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum FrameState {
    Free,
    Contiguous(u64),
    Sparse(SparseVmId),
    /// Memory of this many snapshots. Nobody writes into it.
    Kept(u32),
    Quarantined,
    /// The memory module loses bits here.
    Bad,
}

/// The frames of one demand-paged guest. The shared frames of its snapshot do not count.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct GuestFrames {
    pub now: usize,
    /// The largest number at one time.
    pub most: usize,
    /// The number at the first picture of the guest.
    pub at_picture: Option<usize>,
    /// The largest number since the first picture.
    most_after_picture: usize,
}

impl GuestFrames {
    /// How much the guest grew after its first picture. A guest without a picture has no such number.
    pub fn growth_bytes(self) -> Option<usize> {
        self.at_picture.map(|frames| (self.most_after_picture - frames) * FRAME_2M)
    }

    /// The part of this growth that the guest still has.
    pub fn grown_now_bytes(self) -> usize {
        self.at_picture.map_or(0, |frames| self.now.saturating_sub(frames) * FRAME_2M)
    }
}

/// Unified physical 2 MiB frame allocator sharing one contiguous arena with upward-growing models.
pub struct FramePool {
    base_hpa: u64,
    frames: Vec<FrameState>,
    contiguous_slots: [Option<ContiguousLease>; SLOTS],
    /// The guests with frames of their own.
    guests: Vec<(SparseVmId, GuestFrames)>,
    generation: u64,
    contiguous_count: usize,
    sparse_count: usize,
    /// Part of sparse_count. Two snapshots may hold the same physical frame.
    kept_count: usize,
    quarantined_count: usize,
    bad_count: usize,
    /// The first frame of a model. See [`Self::model_offset`].
    model_first: usize,
}

impl FramePool {
    /// Creates an empty pool over `[base_hpa, base_hpa + capacity_bytes)` aligned down to 2 MiB.
    pub fn new(base_hpa: u64, capacity_bytes: usize) -> Self {
        let count = capacity_bytes / FRAME_2M;
        Self {
            base_hpa,
            frames: vec![FrameState::Free; count],
            contiguous_slots: [None; SLOTS],
            guests: Vec::new(),
            generation: 0,
            contiguous_count: 0,
            sparse_count: 0,
            kept_count: 0,
            quarantined_count: 0,
            bad_count: 0,
            model_first: 0,
        }
    }

    /// The frames of a model with `used` bytes.
    fn model_frames(&self, used: usize) -> core::ops::Range<usize> {
        self.model_first..(self.model_first + used.div_ceil(FRAME_2M)).min(self.frames.len())
    }

    /// The free frames in the order in which guests take them. The side without models comes first,
    /// each side from its upper end.
    fn free_for_guests(&self, model_used_bytes: usize) -> impl Iterator<Item = usize> {
        let model = self.model_frames(model_used_bytes);
        (0..self.model_first)
            .rev()
            .chain((self.model_first..self.frames.len()).rev())
            .filter(move |index| self.frames[*index] == FrameState::Free && !model.contains(index))
    }

    /// Bytes from the base of the pool to the memory of a model.
    pub fn model_offset(&self) -> usize {
        self.model_first * FRAME_2M
    }

    /// Puts the next model on the largest run of usable frames, avoiding both faulty (`Bad`)
    /// and permanently DMA-quarantined (`Quarantined`) frames. No model may be in memory.
    pub fn place_models(&mut self) {
        let mut first = 0;
        let mut best = 0..0;
        for run in self
            .frames
            .split(|&frame| matches!(frame, FrameState::Bad | FrameState::Quarantined))
        {
            if run.len() > best.len() {
                best = first..first + run.len();
            }
            first += run.len() + 1;
        }
        self.model_first = best.start;
    }

    fn is_free(&self, hpa: u64, model_used_bytes: usize) -> Option<usize> {
        let offset = usize::try_from(hpa.checked_sub(self.base_hpa)?).ok()?;
        let index = offset / FRAME_2M;
        let free = self.frames.get(index) == Some(&FrameState::Free);
        (free && !self.model_frames(model_used_bytes).contains(&index)).then_some(index)
    }

    /// Nobody uses the frame of this address.
    pub fn has_free_frame(&self, hpa: u64, model_used_bytes: usize) -> bool {
        self.is_free(hpa, model_used_bytes).is_some()
    }

    /// Takes the frame of a faulty page out of use. Returns `false` when somebody uses the frame.
    pub fn retire_frame(&mut self, hpa: u64, model_used_bytes: usize) -> bool {
        let index = self.is_free(hpa, model_used_bytes);
        if let Some(index) = index {
            self.frames[index] = FrameState::Bad;
            self.bad_count += 1;
        }
        index.is_some()
    }

    pub fn base_hpa(&self) -> u64 {
        self.base_hpa
    }

    pub fn capacity_bytes(&self) -> usize {
        self.frames.len() * FRAME_2M
    }

    pub fn total_frames(&self) -> usize {
        self.frames.len()
    }

    pub fn used_bytes(&self) -> usize {
        (self.contiguous_count + self.sparse_count + self.quarantined_count) * FRAME_2M
    }

    pub fn sparse_bytes(&self) -> usize {
        self.sparse_count * FRAME_2M
    }

    /// Physical memory held by one or more snapshots.
    pub fn snapshot_bytes(&self) -> usize {
        self.kept_count * FRAME_2M
    }

    pub fn contiguous_bytes(&self) -> usize {
        self.contiguous_count * FRAME_2M
    }

    pub fn quarantined_bytes(&self) -> usize {
        self.quarantined_count * FRAME_2M
    }

    /// Highest number of bytes a model growing upward from [`Self::model_offset`] may safely occupy
    /// without colliding with any active contiguous lease, sparse VM frame, quarantined DMA frame,
    /// or bad frame.
    pub fn model_limit_bytes(&self) -> usize {
        let above = &self.frames[self.model_first..];
        above.iter().position(|&state| state != FrameState::Free).unwrap_or(above.len()) * FRAME_2M
    }

    /// Number of 2 MiB frames currently available beside a model of `model_used_bytes`.
    pub fn free_frames_above(&self, model_used_bytes: usize) -> usize {
        let model = self.model_frames(model_used_bytes);
        let free = |frames: &[FrameState]| frames.iter().filter(|&&s| s == FrameState::Free).count();
        free(&self.frames[..model.start]) + free(&self.frames[model.end..])
    }

    /// The same number as [`Self::free_frames_above`] without a look at each frame. No used and no bad
    /// frame lies between the frames of a model, so no frame counts twice.
    pub fn free_frames(&self, model_used_bytes: usize) -> usize {
        let used = self.contiguous_count + self.sparse_count + self.quarantined_count + self.bad_count;
        self.frames.len().saturating_sub(model_used_bytes.div_ceil(FRAME_2M) + used)
    }

    /// Reserves a contiguous top-down run of 2 MiB frames above `model_used_bytes`.
    pub fn reserve_contiguous(
        &mut self,
        model_used_bytes: usize,
        bytes: usize,
    ) -> Result<ContiguousLease, &'static str> {
        let slot = self
            .contiguous_slots
            .iter()
            .position(Option::is_none)
            .ok_or("no free guest slot")?;
        let short = "insufficient contiguous arena RAM for micro-VM";
        let need = bytes.max(1).div_ceil(FRAME_2M);

        // Scan top-down for the highest contiguous Free run of length `need`.
        let mut run = 0usize;
        let mut last = usize::MAX;
        let found_start = self.free_for_guests(model_used_bytes).find(|&idx| {
            run = if idx + 1 == last { run + 1 } else { 1 };
            last = idx;
            run == need
        });
        let first_frame = found_start.ok_or(short)?;
        self.generation = self
            .generation
            .checked_add(1)
            .ok_or("guest generation exhausted")?;
        let lease = ContiguousLease {
            slot,
            generation: self.generation,
            first_frame,
            frame_count: need,
        };
        for frame in &mut self.frames[first_frame..first_frame + need] {
            *frame = FrameState::Contiguous(lease.generation);
        }
        self.contiguous_count += need;
        self.contiguous_slots[slot] = Some(lease);
        Ok(lease)
    }

    pub fn contains_contiguous(&self, lease: ContiguousLease) -> bool {
        lease.slot < SLOTS && self.contiguous_slots[lease.slot] == Some(lease)
    }

    pub fn accessible_contiguous(&self, lease: ContiguousLease) -> bool {
        if !self.contains_contiguous(lease) {
            return false;
        }
        self.frames[lease.first_frame..lease.first_frame + lease.frame_count]
            .iter()
            .all(|&s| s == FrameState::Contiguous(lease.generation))
    }

    /// Permanently quarantines a contiguous lease's physical frames and control slot after a
    /// failed DMA detach so no model or future VM can touch those pages.
    pub fn quarantine_contiguous(&mut self, lease: ContiguousLease) -> bool {
        if !self.accessible_contiguous(lease) {
            return false;
        }
        for frame in &mut self.frames[lease.first_frame..lease.first_frame + lease.frame_count] {
            *frame = FrameState::Quarantined;
        }
        self.contiguous_count -= lease.frame_count;
        self.quarantined_count += lease.frame_count;
        true
    }

    /// Permanently quarantines a 2 MiB-aligned physical range (such as a model weights
    /// [`crate::iommu_domain::ReadWindow`] whose IOMMU close failed) so neither future models,
    /// dense KV caches, nor guest VMs can ever reuse those pages until reboot.
    pub fn quarantine_range(&mut self, hpa: u64, bytes: usize) -> bool {
        let Some(offset) = hpa.checked_sub(self.base_hpa).and_then(|d| usize::try_from(d).ok()) else {
            return false;
        };
        if bytes == 0 || !offset.is_multiple_of(FRAME_2M) || !bytes.is_multiple_of(FRAME_2M) {
            return false;
        }
        let first = offset / FRAME_2M;
        let count = bytes / FRAME_2M;
        let Some(end) = first.checked_add(count).filter(|&e| e <= self.frames.len()) else {
            return false;
        };
        if !self.frames[first..end]
            .iter()
            .all(|s| matches!(s, FrameState::Free | FrameState::Quarantined | FrameState::Bad))
        {
            return false;
        }
        for frame in &mut self.frames[first..end] {
            if *frame == FrameState::Free {
                *frame = FrameState::Quarantined;
                self.quarantined_count += 1;
            }
        }
        true
    }

    /// Releases a non-quarantined contiguous lease back to the unified frame pool.
    pub fn release_contiguous(&mut self, lease: ContiguousLease) -> bool {
        if !self.accessible_contiguous(lease) {
            return false;
        }
        for frame in &mut self.frames[lease.first_frame..lease.first_frame + lease.frame_count] {
            *frame = FrameState::Free;
        }
        self.contiguous_count -= lease.frame_count;
        self.contiguous_slots[lease.slot] = None;
        true
    }

    /// Allocates one 2 MiB physical frame top-down above `model_used_bytes` for `vm_id`.
    pub fn alloc_sparse_frame(&mut self, vm_id: SparseVmId, model_used_bytes: usize) -> Option<u64> {
        let idx = self.free_for_guests(model_used_bytes).next()?;
        self.frames[idx] = FrameState::Sparse(vm_id);
        self.sparse_count += 1;
        let guest = self.guest_mut(vm_id);
        guest.now += 1;
        guest.most = guest.most.max(guest.now);
        guest.most_after_picture = guest.most_after_picture.max(guest.now);
        Some(self.base_hpa + (idx as u64) * (FRAME_2M as u64))
    }

    fn guest_mut(&mut self, vm_id: SparseVmId) -> &mut GuestFrames {
        let index = self.guests.iter().position(|(id, _)| *id == vm_id).unwrap_or_else(|| {
            self.guests.push((vm_id, GuestFrames::default()));
            self.guests.len() - 1
        });
        &mut self.guests[index].1
    }

    /// The frames of a guest that runs. They are zero for a guest without an own frame.
    pub fn guest_frames(&self, vm_id: SparseVmId) -> GuestFrames {
        self.guests.iter().find(|(id, _)| *id == vm_id).map(|(_, guest)| *guest).unwrap_or_default()
    }

    /// The person sees the first picture of the guest now. A later call changes nothing.
    pub fn guest_shows_picture(&mut self, vm_id: SparseVmId) {
        let guest = self.guest_mut(vm_id);
        if guest.at_picture.is_none() {
            guest.at_picture = Some(guest.now);
            guest.most_after_picture = guest.now;
        }
    }

    fn frame_at(&mut self, hpa: u64) -> Option<&mut FrameState> {
        let offset = usize::try_from(hpa.checked_sub(self.base_hpa)?).ok()?;
        if !offset.is_multiple_of(FRAME_2M) {
            return None;
        }
        self.frames.get_mut(offset / FRAME_2M)
    }

    /// Frees a single sparse 2 MiB physical frame back to the pool (e.g. from `virtio-balloon`).
    pub fn free_sparse_frame(&mut self, vm_id: SparseVmId, hpa: u64) -> bool {
        let Some(frame) = self.frame_at(hpa).filter(|frame| **frame == FrameState::Sparse(vm_id)) else {
            return false;
        };
        *frame = FrameState::Free;
        self.sparse_count -= 1;
        self.guest_mut(vm_id).now -= 1;
        true
    }

    /// Gives the frames to a new snapshot. A frame of `vm_id` changes its owner. A frame of an older
    /// snapshot gets one more user. With a frame of anybody else nothing changes.
    pub fn keep_frames(&mut self, vm_id: SparseVmId, hpas: impl Iterator<Item = u64> + Clone) -> bool {
        let known = hpas.clone().all(|hpa| {
            matches!(self.frame_at(hpa), Some(FrameState::Sparse(owner)) if *owner == vm_id)
                || matches!(self.frame_at(hpa), Some(FrameState::Kept(_)))
        });
        if known {
            for frame in hpas {
                let Some(frame) = self.frame_at(frame) else { continue };
                if let FrameState::Kept(users) = frame {
                    *users += 1;
                } else {
                    *frame = FrameState::Kept(1);
                    self.kept_count += 1;
                    self.guest_mut(vm_id).now -= 1;
                }
            }
        }
        known
    }

    /// The bytes that [`Self::release_kept`] frees for these frames now. The frames of another snapshot stay.
    pub fn kept_alone_bytes(&mut self, hpas: impl Iterator<Item = u64>) -> usize {
        hpas.filter(|hpa| matches!(self.frame_at(*hpa), Some(FrameState::Kept(1)))).count() * FRAME_2M
    }

    /// Takes one user from each frame of a snapshot. Returns the number of the frames that are free now.
    pub fn release_kept(&mut self, hpas: impl Iterator<Item = u64>) -> usize {
        let mut freed = 0;
        for hpa in hpas {
            match self.frame_at(hpa) {
                Some(frame @ FrameState::Kept(1)) => {
                    *frame = FrameState::Free;
                    freed += 1;
                }
                Some(FrameState::Kept(users)) => *users -= 1,
                _ => {}
            }
        }
        self.kept_count -= freed;
        self.sparse_count -= freed;
        freed
    }

    /// Releases all sparse 2 MiB frames owned by `vm_id` on VM exit or cancellation.
    pub fn release_all_sparse(&mut self, vm_id: SparseVmId) -> usize {
        let mut freed = 0usize;
        for frame in &mut self.frames {
            if *frame == FrameState::Sparse(vm_id) {
                *frame = FrameState::Free;
                freed += 1;
            }
        }
        self.sparse_count -= freed;
        self.guests.retain(|(id, _)| *id != vm_id);
        freed
    }
}

/// Automatically resolved guest virtual RAM ceiling and vCPU concurrency.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AutoGuestResources {
    /// Virtual RAM ceiling exposed in E820 (2 MiB aligned, demand-paged physically).
    pub virtual_ram_mib: usize,
    /// Number of guest vCPUs to spawn (`1` = BSP sliced, `2..=8` = AP SMP).
    pub vcpus: u8,
}

/// Computes dynamic guest virtual RAM and vCPU sizing when a container omits manual `ram=`/`vcpus=`
/// (passing `0`) or requests more vCPUs than currently free AP cores.
pub fn auto_guest_resources(
    arena_cap_bytes: usize,
    available_aps: usize,
    _gpu_heavy: bool,
    configured_ram_mib: usize,
    configured_vcpus: u8,
) -> AutoGuestResources {
    let arena_mib = arena_cap_bytes >> 20;
    let virtual_ram_mib = if configured_ram_mib > 0 {
        configured_ram_mib.clamp(64, MAX_GUEST_RAM_MIB)
    } else {
        // Every non-IOMMU guest uses 2 MiB sparse demand-paged RAM + virtio-balloon
        // free-page reporting: untouched virtual memory costs 0 physical bytes, so
        // every container gets the same host-scaled dynamic ceiling with no per-app cap.
        let target = (arena_mib / 2).clamp(1024, MAX_GUEST_RAM_MIB);
        target & !1 // 2 MiB aligned
    };

    // Every container dynamically shares the physical AP pool (`vcpu_pool`); idle vCPUs
    // park in HLT and consume zero physical cores. Size each automatic container to at most
    // half the host AP pool (clamped 2..=4) so 2-3 concurrent Linux containers never
    // oversubscribe physical cores and trigger 2 ms preemption/ASID thrash, while keeping
    // the per-container vCPU count deterministic for instant snapshot restore. Explicit
    // `vcpus=N` (e.g. heavy VR game containers) may request up to `MAX_VM_VCPUS`.
    let desired_vcpus = if configured_vcpus > 0 {
        configured_vcpus as usize
    } else if available_aps >= 4 {
        (available_aps / 2).clamp(2, 4)
    } else {
        available_aps
    };
    let vcpus = if available_aps < 2 || desired_vcpus <= 1 {
        1
    } else {
        desired_vcpus
            .min(available_aps)
            .min(crate::mp_table::MAX_VM_VCPUS) as u8
    };

    AutoGuestResources {
        virtual_ram_mib,
        vcpus,
    }
}
