use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kept_memory::Rules;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::storage_cache::START_WAITS_NS;
use cranos_runtime::storage_vfs_hotpath::matches_cache_name;

use super::super::cache::{SNAPSHOTS, collect_matching_snapshots, delete_snapshot};
use super::super::notices::tell_lost_card;
use super::super::snapshot::LiveVmSnapshot;
use super::evict::take_memory;
use crate::mem;
use crate::storage_bridge;
use crate::sync::SpinMutex;
use crate::vm_snapshot_store::{save, wipe};

/// A start of another program waits this long for the disk copy of a closed one.
pub const SAVE_WAIT_NS: u64 = 5_000_000_000;
const RESERVE: usize = 128 << 20;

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
        && (take_memory(Some(limit.saturating_sub(crate::cpu::now_nanos()))) || cache_comes())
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
