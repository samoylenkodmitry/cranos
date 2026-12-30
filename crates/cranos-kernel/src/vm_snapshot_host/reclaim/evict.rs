use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::vm_snapshot::{MemoryNeed, memory_of_closed_programs};

use super::super::cache::{SNAPSHOTS, collect_matching_snapshots};
use super::super::notices::{program_label_into, tell};
use super::super::snapshot::LiveVmSnapshot;
use crate::vm_snapshot_store::save;

pub(super) fn take_memory(patience_ns: Option<u64>) -> bool {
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
