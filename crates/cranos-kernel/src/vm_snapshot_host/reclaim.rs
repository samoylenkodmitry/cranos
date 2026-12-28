use crate::mem;
use crate::storage_bridge;
use crate::sync::SpinMutex;
use crate::vm_snapshot_store::{save, wipe};
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;
use cranos_runtime::kept_memory::Rules;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::storage_cache::START_WAITS_NS;
use cranos_runtime::storage_vfs_hotpath::matches_cache_name;
use cranos_runtime::vm_snapshot::{MemoryNeed, memory_of_closed_programs};

use super::cache::{SNAPSHOTS, collect_matching_snapshots, delete_snapshot};
use super::notices::{program_label, program_label_into, tell, tell_lost_card};
use super::snapshot::LiveVmSnapshot;

/// A start of another program waits this long for the disk copy of a closed one.
pub const SAVE_WAIT_NS: u64 = 5_000_000_000;
const RESERVE: usize = 128 << 20;

/// A guest can get this memory at once, because the disk has the same copies. The copies of the slots
/// `own` belong to the guest and stay.
pub fn spare_bytes(own: &[&str]) -> u64 {
    let mut stack: [Option<Arc<LiveVmSnapshot>>; 16] = [const { None }; 16];
    let mut heap = Vec::new();
    let count = collect_matching_snapshots(
        |snap| Arc::strong_count(snap) == 1 && !own.contains(&snap.store_key()),
        &mut stack,
        &mut heap,
    );
    // The store looks into the list of the copies while it is locked, so the list is free before this question.
    if heap.is_empty() {
        stack[..count]
            .iter()
            .flatten()
            .filter(|snap| snap.is_prepared_with_card() || save::is_saved(snap.store_key()))
            .map(|snap| mem::kept_alone_bytes(&snap.chunk_frames))
            .sum()
    } else {
        heap.iter()
            .filter(|snap| snap.is_prepared_with_card() || save::is_saved(snap.store_key()))
            .map(|snap| mem::kept_alone_bytes(&snap.chunk_frames))
            .sum()
    }
}

fn follow_catalog() {
    static SEEN: SpinMutex<(Option<Arc<[Entry]>>, bool)> = SpinMutex::new((None, false));
    let catalog = crate::live_window::saved_catalog();
    let mut seen = SEEN.lock();
    if seen.1 && crate::vm_snapshot_store::is_open() && !wipe::is_due() {
        crate::store_key::old_system_left();
        crate::svm_uefi::save_stored_again();
    }
    let old_system = crate::store_key::has_old_system();
    if seen.0.as_ref().map(Arc::as_ptr) == catalog.as_ref().map(Arc::as_ptr) && seen.1 == old_system
    {
        return;
    }
    let mut rule_rows = Vec::with_capacity(
        catalog
            .as_ref()
            .map_or(0, |list| list.len().saturating_mul(2)),
    );
    if let Some(list) = catalog.as_ref() {
        for entry in list.iter() {
            for name in crate::session_end::memory_names(entry) {
                if !entry.keep_memory {
                    // This change removes its prepared copy. The person can switch it on again.
                    crate::prepare::try_again(&name);
                }
                rule_rows.push((name, entry.keep_memory));
            }
        }
    }
    let mut rules = Rules::new(rule_rows);
    if old_system {
        // The firmware had the key of this copy, and the copy can hold the sign-in of the person.
        use cranos_runtime::{container_shaders::RECORD, kept_memory};
        for system in [kept_memory::WINDOWS, kept_memory::WINDOWS_PAGES, RECORD] {
            rules = rules.without_system(system);
        }
    }
    *seen = (catalog, old_system);
    drop(seen);
    SNAPSHOTS
        .lock()
        .retain(|snap| !snap.name.starts_with("app:") || rules.allows(snap.store_key()));
    wipe::set_rules(rules);
    crate::compiled_shaders::retain(wipe::allows);
}

/// Works on the copies of closed programs. Returns false when it has nothing to do.
pub fn step() -> bool {
    follow_catalog();
    crate::gpu_bridge::parking::step();
    // A running guest takes memory when it uses it. It would stand still without a free block.
    if mem::free_guest_ram_bytes() < RESERVE {
        storage_bridge::ask_for_cache();
        if !SNAPSHOTS.lock().is_empty() {
            // A program without its place on a disk stays while the memory of the file cache can come.
            let _ = take_memory(storage_bridge::cache_comes_ns());
        }
    } else {
        storage_bridge::ask_when_short();
    }
    save::step()
}

/// Frees up to `need` bytes for a guest that starts now. The copies of the slots `own` belong to it and
/// stay. A copy without its place on a disk stays too.
pub async fn make_room(own: &[&str], need: usize) {
    let mut own_stack: [Option<Arc<LiveVmSnapshot>>; 8] = [const { None }; 8];
    let mut own_heap = Vec::new();
    if !own.is_empty() {
        let list = SNAPSHOTS.lock();
        if own.len() <= own_stack.len() {
            for (dst, slot) in own_stack.iter_mut().zip(own.iter()) {
                *dst = list
                    .iter()
                    .find(|s| matches_cache_name(&s.name, slot))
                    .cloned();
            }
        } else {
            own_heap.reserve(own.len());
            for slot in own {
                own_heap.push(
                    list.iter()
                        .find(|s| matches_cache_name(&s.name, slot))
                        .cloned(),
                );
            }
        }
    }
    let began = crate::cpu::now_nanos();
    let limit = began + SAVE_WAIT_NS;
    let cache_comes = || {
        crate::cpu::now_nanos() < began + START_WAITS_NS
            && storage_bridge::cache_comes_ns().is_some()
    };
    if mem::free_guest_ram_bytes() < need {
        storage_bridge::ask_for_cache();
    }
    while mem::free_guest_ram_bytes() < need
        && (take_memory(Some(limit.saturating_sub(crate::cpu::now_nanos())))
            || cache_comes())
    {
        cranos_runtime::checkpoint().await;
    }
    let _ = (&own_stack, &own_heap);
}

/// Deletes the copies that need a graphics card without a worker. The programs cannot continue.
pub fn drop_copies_without_card() {
    let mut lost_stack: [Option<Arc<LiveVmSnapshot>>; 16] = [const { None }; 16];
    let mut lost_heap = Vec::new();
    let count = collect_matching_snapshots(
        |snap| {
            let card = snap.manifest.card(crate::svm_mmio::RENDER_BASE);
            card.is_some_and(|token| !crate::gpu_bridge::parking::holds(&token))
        },
        &mut lost_stack,
        &mut lost_heap,
    );
    let drop_one = |snap: &Arc<LiveVmSnapshot>| {
        delete_snapshot(&snap.name);
        crate::vm_snapshot_store::delete_slot(snap.store_key());
        if !snap.prepared.load(Ordering::Acquire) {
            tell_lost_card(snap.store_key());
        }
    };
    if lost_heap.is_empty() {
        for snap in lost_stack[..count].iter().flatten() {
            drop_one(snap);
        }
    } else {
        for snap in &lost_heap {
            drop_one(snap);
        }
    }
}

/// A guest with less memory would stop in the middle of its work, so it does not start. The caller asks
/// this when the copy of the guest is in the RAM. The free memory then belongs to the guest alone.
pub fn has_room(need: usize) -> Result<(), String> {
    match need.saturating_sub(mem::free_guest_ram_bytes()) {
        0 => Ok(()),
        missing => Err(cranos_runtime::user_message::memory_is_missing(
            missing as u64,
        )),
    }
}

/// A Linux guest takes its memory in small parts, and most programs never use the whole of it.
pub fn has_room_for_linux(mem_mib: usize) -> Result<(), String> {
    has_room(mem_mib.min(512) << 20)
}

fn take_memory(patience_ns: Option<u64>) -> bool {
    // A persisted system can leave RAM before a saved or unsaved program.
    // Keep the last usable copy when the disk is absent or a save failed.
    let key = cranos_runtime::linux_base::KEY;
    if save::is_saved(key) {
        let mut list = SNAPSHOTS.lock();
        if let Some(index) = list
            .iter()
            .position(|s| s.name == key && Arc::strong_count(s) == 1)
        {
            let released = list.swap_remove(index);
            drop(list);
            drop(released);
            return true;
        }
    }
    // The stored Windows comes back from the disk too.
    if crate::svm_uefi::stored::forget_saved() {
        return true;
    }
    let mut copy_stack: [Option<Arc<LiveVmSnapshot>>; 16] = [const { None }; 16];
    let mut copy_heap = Vec::new();
    let copy_count = collect_matching_snapshots(
        |snap| {
            snap.name.starts_with("app:") && {
                let saving = save::time_left_ns(snap.store_key()).is_some();
                Arc::strong_count(snap) == 1 + saving as usize
            }
        },
        &mut copy_stack,
        &mut copy_heap,
    );
    let left = |snap: &Arc<LiveVmSnapshot>| {
        let key = snap.store_key();
        if snap.is_prepared_with_card() {
            return Some(0);
        }
        save::time_left_ns(key)
            .map(|ns| ns.max(1))
            .or(save::is_saved(key).then_some(0))
    };
    if copy_heap.is_empty() {
        copy_stack[..copy_count].sort_by_key(|snap| {
            !snap
                .as_ref()
                .is_some_and(|s| s.prepared.load(Ordering::Acquire))
        });
        let mut left_stack = [None; 16];
        for (dst, src) in left_stack[..copy_count]
            .iter_mut()
            .zip(copy_stack[..copy_count].iter())
        {
            if let Some(s) = src.as_ref() {
                *dst = left(s);
            }
        }
        match memory_of_closed_programs(&left_stack[..copy_count], patience_ns) {
            MemoryNeed::Take(index) => {
                if let Some(snap) = copy_stack[index].as_ref() {
                    give_up(snap);
                }
            }
            MemoryNeed::Wait => {}
            // CranOS prepares Windows again later. No program loses its work.
            MemoryNeed::Nothing => return crate::svm_uefi::stored::forget_unused(),
        }
    } else {
        copy_heap.sort_by_key(|snap| !snap.prepared.load(Ordering::Acquire));
        let mut left_heap = Vec::with_capacity(copy_heap.len());
        for snap in &copy_heap {
            left_heap.push(left(snap));
        }
        match memory_of_closed_programs(&left_heap, patience_ns) {
            MemoryNeed::Take(index) => give_up(&copy_heap[index]),
            MemoryNeed::Wait => {}
            // CranOS prepares Windows again later. No program loses its work.
            MemoryNeed::Nothing => return crate::svm_uefi::stored::forget_unused(),
        }
    }
    true
}

fn give_up(snap: &Arc<LiveVmSnapshot>) {
    let mut list = SNAPSHOTS.lock();
    let count = list.len();
    list.retain(|other| !Arc::ptr_eq(other, snap));
    let was_there = list.len() < count;
    drop(list);
    if was_there && !save::is_saved(snap.store_key()) {
        // The disk can have an older copy. The program must not go back to it.
        crate::vm_snapshot_store::delete_slot(snap.store_key());
        if snap.is_prepared_with_card() {
            crate::prepare::try_again(snap.store_key());
        }
        if !snap.prepared.load(Ordering::Acquire) {
            let mut msg = String::with_capacity(96);
            msg.push_str("The memory was not enough to keep ");
            if program_label_into(snap.store_key(), &mut msg) {
                msg.push_str(". It starts new next time.");
                tell(msg);
            }
        }
    }
}

/// The copy of a closed program without a place on a disk. It holds its memory until the person starts
/// or quits the program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClosedProgram {
    pub key: String,
    pub label: String,
    pub bytes: u64,
}

pub fn closed_in_ram() -> Vec<ClosedProgram> {
    let mut stack: [Option<Arc<LiveVmSnapshot>>; 16] = [const { None }; 16];
    let mut heap = Vec::new();
    let count = collect_matching_snapshots(
        |snap| {
            let key = snap.store_key();
            !snap.prepared.load(Ordering::Acquire)
                && !save::is_saved(key)
                && save::time_left_ns(key).is_none()
        },
        &mut stack,
        &mut heap,
    );
    let mut out = Vec::with_capacity(count);
    let iter_fn = |snap: &Arc<LiveVmSnapshot>| {
        let key = snap.store_key();
        let label = program_label(key)?;
        Some(ClosedProgram {
            label,
            key: String::from(key),
            bytes: mem::kept_alone_bytes(&snap.chunk_frames),
        })
    };
    if heap.is_empty() {
        out.extend(stack[..count].iter().flatten().filter_map(iter_fn));
    } else {
        out.extend(heap.iter().filter_map(iter_fn));
    }
    out
}

/// Names the closed programs that a restart starts new, because their copy has no place on a disk. A
/// program with a graphics card wakes before the restart and is not one of them.
pub fn only_in_ram() -> Vec<String> {
    let mut stack: [Option<Arc<LiveVmSnapshot>>; 16] = [const { None }; 16];
    let mut heap = Vec::new();
    let count = collect_matching_snapshots(
        |snap| {
            let key = snap.store_key();
            !snap.prepared.load(Ordering::Acquire)
                && !save::is_saved(key)
                && save::time_left_ns(key).is_none()
        },
        &mut stack,
        &mut heap,
    );
    let mut labels = Vec::with_capacity(count);
    let push_if_ram_only = |snap: &Arc<LiveVmSnapshot>| {
        let key = snap.store_key();
        if crate::gpu_bridge::parking::waits_for(key) {
            return None;
        }
        program_label(key)
    };
    if heap.is_empty() {
        labels.extend(stack[..count].iter().flatten().filter_map(push_if_ram_only));
    } else {
        labels.extend(heap.iter().filter_map(push_if_ram_only));
    }
    labels
}
