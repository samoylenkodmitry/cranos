use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::container_shaders::clean_name;
use cranos_runtime::kernel_client_tasks_tray_hotpath::select_first_prepare_candidate;
use cranos_runtime::kernel_prep_bulk_worker_tls_hotpath::SnapshotCacheNameBuf;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::prepare::{can_start_clean, temporary_entry};
use cranos_runtime::system_config::container_key;
use cranos_runtime::vm_snapshot::SnapshotImage;

use crate::home_mark;
use crate::live_window::{self, catalog};
use crate::session_end::{memory_name, own_name, temporary_name};
use crate::vm_snapshot_host as copies;
use crate::vm_snapshot_store as store;

use super::state::{
    BUILD, CHECKED, Candidate, Kind, TRIED, can_prepare, drop_changed, forget_try, gets_card,
    leaves_home,
};

pub(super) async fn next_program() -> Option<Candidate> {
    store::look_now().await;
    let mut found: Vec<(usize, String, String, u64)> = Vec::new();
    let has_place = crate::kept_cards::takes_prepared();
    for (index, entry) in catalog().iter().enumerate() {
        if leaves_home(entry)
            || !can_prepare(entry)
            || !gets_card(entry)
            || live_window::is_in_use(index)
        {
            continue;
        }
        let (key, own) = (memory_name(entry), own_name(entry));
        drop_changed(&key);
        let Some(image) = image_of(entry).await else {
            continue;
        };
        let version = image.version();
        if TRIED
            .lock()
            .iter()
            .any(|(tried, of)| *tried == own && *of == version)
            || !store::can_prepare(&key, version)
            || (!has_place
                && store::with_notes(|notes| {
                    notes
                        .iter()
                        .any(|note| note.key == own && note.needs_card_place(version))
                }))
            // A closed program waits with its card. A preparation would end this card.
            || crate::gpu_bridge::parking::waits_for(&key)
            || has_copy(entry, &key, image).await
        {
            continue;
        }
        found.push((index, key, own, version));
        cranos_runtime::checkpoint().await;
    }
    let first = store::with_notes(|notes| {
        select_first_prepare_candidate(
            found.iter().map(|(_, _, own, ver)| (own.as_str(), *ver)),
            notes,
            BUILD,
        )
    });
    let Some(first) = first else {
        return match next_temporary().await {
            Some(candidate) => Some(candidate),
            None => next_clean_start().await,
        };
    };
    let (index, key, own, version) = found.swap_remove(first);
    let entry = catalog().get(index)?.clone();
    Some(Candidate {
        entry,
        index,
        key,
        own,
        version,
        kind: Kind::Saved,
    })
}

// A program that starts Temporary by default and has no copy for its next start. CranOS keeps no record of the use
// of such a program, so the order of the catalog counts.
async fn next_temporary() -> Option<Candidate> {
    for (index, own) in catalog().iter().enumerate() {
        let (entry, key) = (temporary_entry(own), temporary_name(own));
        if !leaves_home(own) || !can_prepare(&entry) || entry.share_group.is_some() {
            // The person chose another mode for the program.
            if copies::has_copy(&key) || crate::gpu_bridge::parking::waits_for(&key) {
                crate::session_end::delete_memory(&key);
                crate::gpu_bridge::parking::end(&key);
            }
            forget_try(&key);
            continue;
        }
        drop_changed(&key);
        if crate::gpu_bridge::parking::waits_for(&key) {
            if copies::is_prepared(&key) {
                continue;
            }
            // The copy of this card is gone.
            crate::gpu_bridge::parking::end(&key);
        }
        if !gets_card(&entry) {
            continue;
        }
        let Some(image) = image_of(&entry).await else {
            continue;
        };
        let version = image.version();
        let is_refused = store::with_notes(|notes| {
            let has_place = crate::kept_cards::takes_prepared();
            let mut own = notes.iter().filter(|note| note.key == key);
            own.any(|note| {
                note.refuses(version, BUILD) || !has_place && note.needs_card_place(version)
            })
        });
        if is_refused
            || TRIED
                .lock()
                .iter()
                .any(|(tried, of)| *tried == key && *of == version)
            || !store::can_prepare(&key, version)
            || has_copy(&entry, &key, image).await
        {
            continue;
        }
        return Some(Candidate {
            entry: own.clone(),
            index,
            own: key.clone(),
            key,
            version,
            kind: Kind::Temporary,
        });
    }
    None
}

// The last used program without files from a clean start. Programs with one image and one command have the same
// files, also when their homes are different.
async fn next_clean_start() -> Option<Candidate> {
    let mut found: Option<(u32, Candidate)> = None;
    for (index, entry) in catalog().iter().enumerate() {
        if !can_start_clean(entry) || !gets_card(entry) {
            continue;
        }
        let own = own_name(entry);
        let used = store::with_notes(|notes| {
            let note = notes
                .iter()
                .find(|note| note.key == own && note.is_wanted());
            // A person chose this mode for the program. A temporary start leaves no note.
            note.map(|note| note.used)
                .or(leaves_home(entry).then_some(0))
        });
        let Some(used) = used else { continue };
        if found.as_ref().is_some_and(|(other, _)| *other >= used) {
            continue;
        }
        let Some(image) = image_of(entry).await else {
            continue;
        };
        let version = image.version();
        let program = container_key(entry);
        let clean = clean_name(&program, version);
        let key = clean_key(&program);
        if !crate::compiled_shaders::needs(&clean)
            || TRIED
                .lock()
                .iter()
                .any(|(tried, of)| *tried == key && *of == version)
            || store::with_notes(|notes| {
                notes
                    .iter()
                    .any(|note| note.key == key && note.refuses(version, BUILD))
            })
        {
            continue;
        }
        let candidate = Candidate {
            entry: entry.clone(),
            index,
            own: key.clone(),
            key,
            version,
            kind: Kind::Clean(clean),
        };
        found = Some((used, candidate));
        cranos_runtime::checkpoint().await;
    }
    found.map(|(_, candidate)| candidate)
}

// The name of the notes about the clean starts of a program.
fn clean_key(program: &str) -> String {
    let mut key = String::with_capacity(6 + program.len());
    key.push_str("clean:");
    key.push_str(program);
    key
}

async fn image_of(entry: &Entry) -> Option<SnapshotImage> {
    let disk = entry.disk();
    let image = crate::read_later::read_later(|| {
        crate::svm_mmio::GuestDiskFile::open(&disk)
            .ok()
            .and_then(|mut file| file.snapshot_image())
    });
    image.await.filter(|image| image.has_identity())
}

async fn has_copy(entry: &Entry, key: &str, image: SnapshotImage) -> bool {
    let cache_key = SnapshotCacheNameBuf::from_slot(key);
    let number = match copies::get_snapshot(cache_key.as_str()) {
        Some(snap) => match &snap.manifest.platform {
            Some(platform) if platform.image == image => Some(platform.home_write_seq),
            _ => None,
        },
        None if store::has_version(key, image.version()) => store::home_seq(key),
        None => None,
    };
    let Some(number) = number else { return false };
    if !entry.has_persistent_home()
        || CHECKED
            .lock()
            .iter()
            .any(|(checked_key, checked_num)| *checked_num == number && checked_key == key)
    {
        return true;
    }
    let same = if let Some(home) = entry.home {
        match crate::guest_volume::ready(home).await {
            Ok(mut volume) => volume
                .read_fingerprint()
                .await
                .is_none_or(|now| now == number),
            // The start of the program tells the reason.
            Err(_) => true,
        }
    } else {
        home_mark::may_continue(number, entry.home_dir.as_deref()).await
    };
    if same {
        CHECKED.lock().push((String::from(key), number));
    }
    same
}
