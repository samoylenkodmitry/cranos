use crate::mem;
use crate::sync::SpinMutex;
use crate::vm_snapshot_store::{Expected, save, wipe};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_runtime::storage_vfs_hotpath::{
    SnapshotHostEntryView, SnapshotSavingView, matches_cache_name, write_snapshot_host_status_json,
};
use cranos_runtime::vm_snapshot::{SnapshotImage, SnapshotManifest, cache_name};

use super::reclaim::only_in_ram;
use super::snapshot::LiveVmSnapshot;

pub(super) static SNAPSHOTS: SpinMutex<Vec<Arc<LiveVmSnapshot>>> = SpinMutex::new(Vec::new());

/// All managed images use the same diskless guest.
pub fn has_base_snapshot(_image: &str) -> bool {
    use cranos_runtime::linux_base::{KEY, ready};
    get_snapshot(KEY).is_some_and(|s| ready(&s.manifest, s.cookie_version())) || save::is_saved(KEY)
}

/// Returns the number of the home in the saved memory of a program. 0 comes from an older CranOS.
pub fn saved_home_seq(app_key: &str) -> Option<u64> {
    let Some(snap) = get_snapshot_for_slot(app_key) else {
        return crate::vm_snapshot_store::home_seq(app_key);
    };
    Some(
        snap.manifest
            .platform
            .as_ref()
            .map_or(0, |p| p.home_write_seq),
    )
}

fn in_ram(slot: &str, accept: impl Fn(&SnapshotManifest) -> bool) -> Option<Arc<LiveVmSnapshot>> {
    let snap = get_snapshot_for_slot(slot)?;
    if accept(&snap.manifest) {
        return Some(snap);
    }
    let _ = delete_snapshot(&snap.name);
    None
}

/// An existing program can still have its old processor and memory settings.
pub async fn load_or_get_app_snapshot_checked(
    slot: &str,
    image: SnapshotImage,
    home: Option<u64>,
    mem_mib: usize,
    vcpus: u8,
    previous: Option<(usize, u8)>,
) -> Option<Arc<LiveVmSnapshot>> {
    let accept = |m: &SnapshotManifest| {
        m.matches_guest(slot, image, home, mem_mib, vcpus)
            || previous.is_some_and(|(mem, n)| m.matches_guest(slot, image, home, mem, n))
    };
    if let Some(snap) = in_ram(slot, accept) {
        return Some(snap);
    }
    // Only a cache miss needs the initial disk probe at power-on.
    if slot == cranos_runtime::linux_base::KEY {
        crate::vm_snapshot_store::opened().await;
        if !crate::boot_trace::snapshot_store_recorded() && crate::vm_snapshot_store::is_open() {
            crate::boot_trace::record_snapshot_store_ready();
        }
    }
    // When either layout is possible the manifest above makes the final decision.
    let (mem_mib, vcpus) = if previous.is_some() {
        (0, 0)
    } else {
        (mem_mib, vcpus)
    };
    let expected = Expected {
        image_size: image.size,
        home_write_seq: home.unwrap_or(0),
        mem_mib,
        vcpus,
    };
    let mut snap = crate::vm_snapshot_store::load_snapshot(slot, expected, accept).await?;
    if let Some(inner) = Arc::get_mut(&mut snap) {
        inner.name = cache_name(slot);
    }
    snap.set_prepared(crate::vm_snapshot_store::is_prepared(slot));
    insert_snapshot(Arc::clone(&snap));
    Some(snap)
}

/// No person used this program since CranOS made its copy.
pub fn is_prepared(slot: &str) -> bool {
    match get_snapshot_for_slot(slot) {
        Some(snap) => snap.prepared.load(Ordering::Acquire),
        None => crate::vm_snapshot_store::is_prepared(slot),
    }
}

pub(super) fn collect_matching_snapshots(
    mut pred: impl FnMut(&Arc<LiveVmSnapshot>) -> bool,
    stack: &mut [Option<Arc<LiveVmSnapshot>>; 16],
    heap: &mut Vec<Arc<LiveVmSnapshot>>,
) -> usize {
    heap.clear();
    let list = SNAPSHOTS.lock();
    let mut count = 0usize;
    for snap in list.iter() {
        if !pred(snap) {
            continue;
        }
        if heap.is_empty() && count < stack.len() {
            stack[count] = Some(Arc::clone(snap));
            count += 1;
        } else {
            if heap.is_empty() {
                heap.reserve(list.len());
                for slot in stack.iter_mut() {
                    if let Some(a) = slot.take() {
                        heap.push(a);
                    }
                }
            }
            heap.push(Arc::clone(snap));
        }
    }
    if heap.is_empty() { count } else { heap.len() }
}

pub fn insert_snapshot(snap: Arc<LiveVmSnapshot>) {
    if snap.name.starts_with("app:") && !wipe::allows(snap.store_key()) {
        return;
    }
    crate::boot_trace::record_snapshot_ready(&snap.name);
    let mut list = SNAPSHOTS.lock();
    list.retain(|s| s.name != snap.name);
    list.push(snap);
}

/// Keeps the memory of a program in the RAM and starts its way to the disk.
pub fn keep(copy: save::Copy) {
    if !wipe::allows(&copy.key) {
        crate::kprintln!("[vm-snapshot] '{}' keeps no memory", copy.key);
        return;
    }
    copy.snap.set_prepared(copy.prepared);
    insert_snapshot(Arc::clone(&copy.snap));
    if copy.snap.is_prepared_with_card() {
        // The program must not go back to an older copy.
        crate::vm_snapshot_store::delete_slot(&copy.key);
    } else {
        save::start(copy);
    }
}

/// Deletes the copy of a prepared program. Nobody used the program, so nobody gets a message.
pub fn forget_prepared(slot: &str) {
    SNAPSHOTS
        .lock()
        .retain(|snap| !matches_cache_name(&snap.name, slot) || !snap.is_prepared_with_card());
}

/// Returns true when the copy of a closed program is on the disk after this time.
pub fn saves_within(ns: u64) -> bool {
    let list = SNAPSHOTS.lock();
    list.iter()
        .any(|snap| save::time_left_ns(snap.store_key()).is_some_and(|left| left <= ns))
}

/// The memory for the way of these copies from the disk into the RAM.
pub fn bytes_on_disk(slot: &str) -> u64 {
    match get_snapshot_for_slot(slot) {
        Some(_) => 0,
        None => crate::vm_snapshot_store::ram_bytes(slot).unwrap_or(0),
    }
}

/// Returns true when the RAM or the disk has a copy of this program.
pub fn has_copy(key: &str) -> bool {
    get_snapshot_for_slot(key).is_some() || crate::vm_snapshot_store::has_slot(key)
}

#[allow(dead_code)]
pub fn get_snapshot(name: &str) -> Option<Arc<LiveVmSnapshot>> {
    SNAPSHOTS.lock().iter().find(|s| s.name == name).cloned()
}

pub(super) fn get_snapshot_for_slot(slot: &str) -> Option<Arc<LiveVmSnapshot>> {
    SNAPSHOTS
        .lock()
        .iter()
        .find(|s| matches_cache_name(&s.name, slot))
        .cloned()
}

pub fn delete_snapshot(name: &str) -> bool {
    let mut list = SNAPSHOTS.lock();
    let before = list.len();
    list.retain(|s| s.name != name);
    list.len() < before
}

pub fn clear_snapshots() -> usize {
    crate::compiled_shaders::retain(|_| false);
    let mut list = SNAPSHOTS.lock();
    let count = list.len();
    list.clear();
    count
}

fn snapshot_entry_view(s: &LiveVmSnapshot) -> SnapshotHostEntryView<'_> {
    let has_platform = s.manifest.platform.is_some();
    SnapshotHostEntryView {
        name: &s.name,
        version: if has_platform { 2 } else { 1 },
        has_platform,
        cookie_gpa: s.manifest.platform.as_ref().map_or(0, |p| p.cookie_gpa),
        ram_mib: s.manifest.mem_mib,
        chunks: s.chunk_frames.len(),
        manifest_bytes: s.manifest_bytes,
        vcpus: s.manifest.vcpus.len(),
        clones_spawned: s.clones_spawned.load(Ordering::Relaxed),
        total_cow_faults: s.total_cow_faults.load(Ordering::Relaxed),
        created_ms: s.created_ms,
    }
}

pub fn status_json() -> String {
    const DUMMY_SNAP_VIEW: SnapshotHostEntryView<'static> = SnapshotHostEntryView {
        name: "",
        version: 1,
        has_platform: false,
        cookie_gpa: 0,
        ram_mib: 0,
        chunks: 0,
        manifest_bytes: 0,
        vcpus: 0,
        clones_spawned: 0,
        total_cow_faults: 0,
        created_ms: 0,
    };
    const DUMMY_SAVE_VIEW: SnapshotSavingView<'static> = SnapshotSavingView {
        label: "",
        done_mib: 0,
        total_mib: 0,
    };
    let mut snap_stack: [Option<Arc<LiveVmSnapshot>>; 16] = [const { None }; 16];
    let mut snap_heap = Vec::new();
    let snap_count = collect_matching_snapshots(|_| true, &mut snap_stack, &mut snap_heap);

    let mut view_stack = [DUMMY_SNAP_VIEW; 16];
    let mut view_heap = Vec::new();
    let snap_views: &[SnapshotHostEntryView<'_>] = if snap_heap.is_empty() {
        for (i, s) in snap_stack[..snap_count].iter().flatten().enumerate() {
            view_stack[i] = snapshot_entry_view(s);
        }
        &view_stack[..snap_count]
    } else {
        view_heap.reserve(snap_heap.len());
        for s in &snap_heap {
            view_heap.push(snapshot_entry_view(s));
        }
        &view_heap
    };

    let store = crate::vm_snapshot_store::status_json();
    let prepare = crate::prepare::status_json();
    let busy = save::busy();
    let ram_only = only_in_ram();
    let (used, sparse, kept) = mem::guest_memory_usage();
    let storage = crate::storage_bridge::guest_ram_bytes();
    let free = mem::free_guest_ram_bytes();
    let loading = crate::vm_snapshot_store::load_percent();

    let mut save_stack = [DUMMY_SAVE_VIEW; 16];
    let mut save_heap = Vec::new();
    let saving_views: &[SnapshotSavingView<'_>] = if busy.len() <= save_stack.len() {
        for (dst, c) in save_stack.iter_mut().zip(busy.iter()) {
            *dst = SnapshotSavingView {
                label: &c.label,
                done_mib: c.done_mib,
                total_mib: c.total_mib,
            };
        }
        &save_stack[..busy.len()]
    } else {
        save_heap.reserve(busy.len());
        for c in &busy {
            save_heap.push(SnapshotSavingView {
                label: &c.label,
                done_mib: c.done_mib,
                total_mib: c.total_mib,
            });
        }
        &save_heap
    };

    let est = 256
        + snap_views.len().saturating_mul(224)
        + saving_views.len().saturating_mul(64)
        + prepare.len()
        + store.len();
    let mut out = String::with_capacity(est);
    write_snapshot_host_status_json(
        &mut out,
        sparse,
        used,
        kept,
        storage,
        free,
        snap_views,
        saving_views,
        loading,
        &ram_only,
        &prepare,
        &store,
    );
    out
}
