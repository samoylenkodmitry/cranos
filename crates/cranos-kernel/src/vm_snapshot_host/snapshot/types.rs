use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, Ordering};

use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::vm_snapshot::SnapshotManifest;

use crate::mem;
use crate::npt::NptTable;

/// Immutable live VM snapshot holding dedicated 2 MiB physical frames mapped read-only into
/// every CoW-forked child VM. Dropping the last `Arc<LiveVmSnapshot>` returns all snapshot
/// frames to the unified 2 MiB [`crate::mem`] `FramePool`.
pub struct LiveVmSnapshot {
    pub name: String,
    pub guest_ram_bytes: usize,
    /// The chunks have their SHA-256 only after a load from the disk.
    pub manifest: SnapshotManifest,
    pub manifest_bytes: usize,
    /// Two snapshots can use the same frame.
    pub chunk_frames: Vec<(usize, u64)>,
    pub created_ms: u64,
    /// No person used the program yet. See [`crate::prepare`].
    pub prepared: AtomicBool,
    pub clones_spawned: AtomicU64,
    pub total_cow_faults: AtomicU64,
}

impl Drop for LiveVmSnapshot {
    fn drop(&mut self) {
        mem::release_kept_guest_frames(&self.chunk_frames);
    }
}

impl LiveVmSnapshot {
    /// Constructs a live RAM snapshot from 2 MiB frames that came from the disk and are verified.
    pub fn from_loaded_parts(
        name: String,
        guest_ram_bytes: usize,
        manifest: SnapshotManifest,
        manifest_bytes: usize,
        sparse_vm_id: SparseVmId,
        chunk_frames: Vec<(usize, u64)>,
    ) -> Self {
        mem::keep_guest_frames(sparse_vm_id, &chunk_frames);
        Self::with_kept_frames(
            name,
            guest_ram_bytes,
            manifest,
            manifest_bytes,
            chunk_frames,
        )
    }

    pub(super) fn with_kept_frames(
        name: String,
        guest_ram_bytes: usize,
        manifest: SnapshotManifest,
        manifest_bytes: usize,
        chunk_frames: Vec<(usize, u64)>,
    ) -> Self {
        Self {
            name,
            guest_ram_bytes,
            manifest,
            manifest_bytes,
            chunk_frames,
            created_ms: crate::cpu::now_nanos() / 1_000_000,
            prepared: AtomicBool::new(false),
            clones_spawned: AtomicU64::new(0),
            total_cow_faults: AtomicU64::new(0),
        }
    }

    pub fn set_prepared(&self, prepared: bool) {
        self.prepared.store(prepared, Ordering::Release);
    }

    /// CranOS prepared this program with its card. The card does not survive a loss of power, so the copy
    /// stays in the RAM only.
    pub fn is_prepared_with_card(&self) -> bool {
        self.prepared.load(Ordering::Acquire)
            && self.manifest.card(crate::svm_mmio::RENDER_BASE).is_some()
    }

    pub(in crate::vm_snapshot_host) fn store_key(&self) -> &str {
        self.name.strip_prefix("app:").unwrap_or(&self.name)
    }

    /// Creates a new isolated VM [`NptTable`] backed read-only by this snapshot's immutable
    /// 2 MiB frames (zero 2 MiB memory copies) plus a fresh [`SparseVmId`] for private CoW writes.
    pub fn fork_cow_npt(&self) -> Result<(NptTable, SparseVmId), String> {
        let npt = NptTable::new_guest_ram_cow_snapshot(self.guest_ram_bytes, &self.chunk_frames)?;
        let clone_vm_id = mem::next_sparse_vm_id();
        self.clones_spawned.fetch_add(1, Ordering::Relaxed);
        Ok((npt, clone_vm_id))
    }

    pub fn record_cow_faults(&self, count: u64) {
        if count > 0 {
            self.total_cow_faults.fetch_add(count, Ordering::Relaxed);
        }
    }
}
