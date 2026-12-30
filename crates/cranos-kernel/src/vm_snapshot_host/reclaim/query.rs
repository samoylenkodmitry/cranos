use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use super::super::cache::collect_matching_snapshots;
use super::super::notices::program_label;
use super::super::snapshot::LiveVmSnapshot;
use crate::mem;
use crate::vm_snapshot_store::save;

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
