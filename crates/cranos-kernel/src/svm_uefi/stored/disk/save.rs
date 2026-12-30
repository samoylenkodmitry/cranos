use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::kept_memory::{WINDOWS, WINDOWS_PAGES};
use cranos_runtime::packed_chunk::CHUNK;
use cranos_runtime::win_snapshot::StoredWindows;
use sha2::{Digest, Sha256};

use super::super::{STORED, current};
use super::layout::{Parts, processor};
use crate::kprintln;
use crate::store_key::{self, Kind};
use crate::vm_snapshot_store::pack::Bytes;
use crate::vm_snapshot_store::save::{self, System};

// Queues the pages for the disk when the containers changed other ones than before. The disk has the stored guest.
pub(in crate::svm_uefi) fn save_pages() {
    let Some(copy) = current().filter(|_| may_save() && is_saved()) else {
        return;
    };
    let Some(record) = *copy.record.lock() else {
        return;
    };
    let Some(pages) = copy.start_pages.lock().take_for_disk() else {
        return;
    };
    let bytes = pages.to_bytes(&record);
    if bytes.len() > CHUNK {
        return;
    }
    save::start_system(System {
        memory: Arc::new(Bytes::new(bytes)),
        key: WINDOWS_PAGES,
        label: "Windows",
        about: Vec::new(),
        mem_mib: (CHUNK >> 20) as u32,
        vcpus: 1,
        only_free: true,
        ends_first: false,
    });
}

pub(in crate::svm_uefi::stored) fn has_pages() -> bool {
    save::time_left_ns(WINDOWS_PAGES).is_some() || save::is_saved(WINDOWS_PAGES)
}

fn may_save() -> bool {
    store_key::can_save(Kind::Systems) && !store_key::has_old_system()
}

pub(in crate::svm_uefi) fn waits_for_key() -> bool {
    !store_key::is_settled() && crate::vm_snapshot_store::may_have_slot(WINDOWS)
}

pub(in crate::svm_uefi) fn save() {
    let Some(copy) = current().filter(|copy| copy.quiet) else {
        return;
    };
    if !may_save() || copy.saved.swap(true, Ordering::Relaxed) {
        return;
    }
    let mut disks = Vec::with_capacity(copy.disks.len());
    for disk in &copy.disks {
        disks.push(disk.runs());
    }
    let record = StoredWindows {
        processor: processor(),
        manifest: copy.manifest.clone(),
        others: copy.others.clone(),
        network_card: copy.network_card,
        agent: copy.agent.clone(),
        disks,
    };
    let (mem_mib, vcpus) = (copy.manifest.source.mem_mib, copy.processors() as u8);
    match record.encode() {
        Ok(about) => {
            *copy.record.lock() = Some(Sha256::digest(&about).into());
            save::start_system(System {
                memory: Arc::new(Parts::new(copy)),
                key: WINDOWS,
                label: "Windows",
                about,
                mem_mib,
                vcpus,
                only_free: false,
                ends_first: false,
            });
        }
        Err(why) => kprintln!("[uefi] the stored guest stays in the RAM: {why}"),
    }
}

pub(in crate::svm_uefi) fn save_again() {
    if let Some(copy) = current().filter(|_| !is_saving() && !save::is_saved(WINDOWS)) {
        copy.saved.store(false, Ordering::Relaxed);
        copy.start_pages.lock().save_again();
    }
}

pub(in crate::svm_uefi::stored) fn is_saving() -> bool {
    save::time_left_ns(WINDOWS).is_some()
}

pub(in crate::svm_uefi::stored) fn is_saved() -> bool {
    let tried = STORED
        .lock()
        .as_ref()
        .is_some_and(|copy| copy.saved.load(Ordering::Relaxed));
    tried && save::is_saved(WINDOWS)
}

pub(in crate::svm_uefi::stored) fn cancel() {
    save::cancel(WINDOWS);
}

pub(in crate::svm_uefi::stored) fn delete() -> bool {
    let had_pages = crate::vm_snapshot_store::delete_slot(WINDOWS_PAGES);
    crate::vm_snapshot_store::delete_slot(WINDOWS) | had_pages
}

pub(in crate::svm_uefi::stored) fn state() -> &'static str {
    match () {
        _ if is_saving() => "saving",
        _ if is_saved() => "saved",
        // CranOS found no place for the new one, or its save comes.
        _ if crate::vm_snapshot_store::has_slot(WINDOWS) => "older copy",
        _ => "no copy",
    }
}
