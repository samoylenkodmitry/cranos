mod allocator;
mod arena;
mod dma;
mod guests;
mod init;
mod large;
mod memory_check_ops;
mod zero;

pub(crate) use allocator::ALLOCATOR;
#[cfg(feature = "wgpu-custom")]
pub use allocator::alloc_counters;
pub use allocator::{MemoryStats, heap_free_bytes, stats};
pub use arena::{
    acquire_model_arena, adopt_pending_leave_job, begin_release_model_arena, free_arena_range,
    is_model_arena_release_pending, model_arena_cap_range, model_weights_window,
    poll_pending_model_arena_release, quarantine_model_weights, release_model_arena,
    reserve_dense_kv, reserve_dense_kv_unzeroed,
};
pub use dma::{alloc_dma_zeroed, alloc_zeroed_page_phys};
pub use guests::{
    acquire_vm_arena, alloc_sparse_guest_frame, alloc_sparse_guest_frame_zeroed,
    free_guest_ram_bytes, free_sparse_guest_frame, free_sparse_guest_frame_clean, guest_frames,
    guest_memory_usage, guest_shows_picture, keep_guest_frames, kept_alone_bytes,
    next_sparse_vm_id, prezero_idle_turn, quarantine_vm_arena, release_all_sparse_guest_frames,
    release_kept_guest_frames, release_vm_arena, sparse_guest_ram_bytes, vm_arena_accessible,
    vm_arena_reserved, vm_arena_used_bytes,
};
pub use init::{held_bad_pages, init};
pub use memory_check_ops::{check_areas, claim_free, may_use, retire_page};
pub use zero::{
    copy_bytes_fast_nt, copy_bytes_fast_nt_unfenced, nt_store_fence, write_guest_bytes_nt,
    zero_bytes_fast,
};
