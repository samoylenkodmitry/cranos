use core::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::frame_pool::{ContiguousLease, FRAME_2M, FramePool, GuestFrames, SparseVmId};
use cranos_runtime::memory_check::BLOCK;

use crate::memory_check;

use super::allocator::PAGE_SIZE;
use super::arena::{MODEL_ARENA_BASE, MODEL_ARENA_CAP, MODEL_ARENA_USED};
use super::init::HELD;

static NEXT_SPARSE_VM_ID: AtomicU64 = AtomicU64::new(1);
static GUEST_RAM: std::sync::Mutex<Option<FramePool>> = std::sync::Mutex::new(None);

pub(super) fn guest_ram() -> std::sync::MutexGuard<'static, Option<FramePool>> {
    let mut guard = GUEST_RAM.lock().unwrap_or_else(|e| e.into_inner());
    if guard.is_none() {
        let base = MODEL_ARENA_BASE.load(Ordering::Acquire);
        let cap = MODEL_ARENA_CAP.load(Ordering::Acquire);
        if base != 0 && cap > 0 {
            let mut pool = FramePool::new(base, cap);
            for range in HELD.lock().ranges() {
                for page in (range.start()..range.end()).step_by(PAGE_SIZE) {
                    pool.retire_frame(page, 0);
                }
            }
            pool.place_models();
            *guard = Some(pool);
        }
    }
    guard
}

/// Model growth and guest reservations share a single unified 2 MiB frame pool lock.
pub fn acquire_vm_arena(size_bytes: usize) -> Result<(u64, ContiguousLease), &'static str> {
    let mut guests = guest_ram();
    let Some(pool) = guests.as_mut() else {
        return Err("no physical arena for micro-VM");
    };
    let lease = pool.reserve_contiguous(MODEL_ARENA_USED.load(Ordering::Acquire), size_bytes)?;
    let start = pool.base_hpa() + lease.offset() as u64;
    memory_check::take_back(start, start + lease.bytes() as u64);
    Ok((start, lease))
}

pub fn vm_arena_accessible(lease: ContiguousLease) -> bool {
    guest_ram()
        .as_ref()
        .is_some_and(|pool| pool.accessible_contiguous(lease))
}

pub fn vm_arena_reserved(lease: ContiguousLease) -> bool {
    guest_ram()
        .as_ref()
        .is_some_and(|pool| pool.contains_contiguous(lease))
}

pub fn release_vm_arena(lease: ContiguousLease) -> bool {
    guest_ram()
        .as_mut()
        .is_some_and(|pool| pool.release_contiguous(lease))
}

pub fn quarantine_vm_arena(lease: ContiguousLease) {
    if let Some(pool) = guest_ram().as_mut() {
        pool.quarantine_contiguous(lease);
    }
}

/// Allocates a fresh owner ID for a demand-paged sparse VM in the unified 2 MiB frame pool.
pub fn next_sparse_vm_id() -> SparseVmId {
    SparseVmId(NEXT_SPARSE_VM_ID.fetch_add(1, Ordering::Relaxed))
}

/// Allocates one 2 MiB physical frame top-down above active GGUF model weights.
pub fn alloc_sparse_guest_frame(vm_id: SparseVmId) -> Option<u64> {
    let mut guests = guest_ram();
    let pool = guests.as_mut()?;
    let frame = pool.alloc_sparse_frame(vm_id, MODEL_ARENA_USED.load(Ordering::Acquire))?;
    memory_check::take_back(frame, frame + BLOCK);
    Some(frame)
}

/// Returns one reclaimed 2 MiB physical frame back to the unified frame pool.
pub fn free_sparse_guest_frame(vm_id: SparseVmId, hpa: u64) -> bool {
    guest_ram()
        .as_mut()
        .is_some_and(|pool| pool.free_sparse_frame(vm_id, hpa))
}

/// Releases all sparse 2 MiB physical frames belonging to `vm_id` on VM exit.
pub fn release_all_sparse_guest_frames(vm_id: SparseVmId) -> usize {
    guest_ram()
        .as_mut()
        .map_or(0, |pool| pool.release_all_sparse(vm_id))
}

/// The memory that comes back with the end of this snapshot. See [`FramePool::kept_alone_bytes`].
pub fn kept_alone_bytes(chunks: &[(usize, u64)]) -> u64 {
    guest_ram().as_mut().map_or(0, |pool| {
        pool.kept_alone_bytes(chunks.iter().map(|&(_, hpa)| hpa)) as u64
    })
}

/// The memory that a guest has of its own. See [`GuestFrames`].
pub fn guest_frames(vm_id: SparseVmId) -> GuestFrames {
    guest_ram()
        .as_ref()
        .map_or_else(GuestFrames::default, |pool| pool.guest_frames(vm_id))
}

/// The person sees the first picture of this guest now.
pub fn guest_shows_picture(vm_id: SparseVmId) {
    if let Some(pool) = guest_ram().as_mut() {
        pool.guest_shows_picture(vm_id);
    }
}

/// Gives the frames of `chunks` to a snapshot. See [`FramePool::keep_frames`].
pub fn keep_guest_frames(vm_id: SparseVmId, chunks: &[(usize, u64)]) -> bool {
    guest_ram()
        .as_mut()
        .is_some_and(|pool| pool.keep_frames(vm_id, chunks.iter().map(|&(_, hpa)| hpa)))
}

/// A snapshot with these `chunks` ends.
pub fn release_kept_guest_frames(chunks: &[(usize, u64)]) {
    if let Some(pool) = guest_ram().as_mut() {
        pool.release_kept(chunks.iter().map(|&(_, hpa)| hpa));
    }
}

/// Memory that a new guest can get.
pub fn free_guest_ram_bytes() -> usize {
    let used = MODEL_ARENA_USED.load(Ordering::Acquire);
    guest_ram()
        .as_ref()
        .map_or(0, |pool| pool.free_frames(used) * FRAME_2M)
}

/// Actual reserved guest RAM bytes across contiguous leases, sparse demand frames, and quarantine.
pub fn vm_arena_used_bytes() -> usize {
    guest_ram().as_ref().map_or(0, FramePool::used_bytes)
}

/// Bytes currently held by sparse non-contiguous demand-paged guest frames.
pub fn sparse_guest_ram_bytes() -> usize {
    guest_ram().as_ref().map_or(0, FramePool::sparse_bytes)
}

/// Closing a guest can transfer its frames to a snapshot between two requests.
pub fn guest_memory_usage() -> (usize, usize, usize) {
    guest_ram().as_ref().map_or((0, 0, 0), |pool| {
        (
            pool.used_bytes(),
            pool.sparse_bytes(),
            pool.snapshot_bytes(),
        )
    })
}
