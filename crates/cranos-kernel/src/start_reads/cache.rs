use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::start_reads::{Ahead, Lists, Reads};
use cranos_runtime::vfs_bridge::MAX_VFS_BULK_PAYLOAD_BYTES;

use crate::read_later::read_later;
use crate::storage_bridge::{Direct, active_service_vol, direct_read, read_file_later};
use crate::sync::SpinMutex;

const MOST_IMAGES: usize = 32;

struct Known {
    image: String,
    lists: Lists,
    // The disk has no copy of the last change.
    is_new: bool,
}

static LISTS: SpinMutex<Vec<Known>> = SpinMutex::new(Vec::new());

fn keep(all: &mut Vec<Known>, known: Known) {
    all.retain(|old| old.image != known.image);
    if all.len() >= MOST_IMAGES {
        all.remove(0);
    }
    all.push(known);
}

pub(super) fn ahead(lists: &Lists, program: u64, len: u64) -> Ahead {
    lists
        .get(program)
        .map(|list| Ahead::new(list, len))
        .unwrap_or_default()
}

pub(super) fn lookup_ahead(image: &str, program: u64, len: u64) -> Option<Ahead> {
    let all = LISTS.lock();
    let known = all.iter().find(|known| known.image == image)?;
    Some(ahead(&known.lists, program, len))
}

pub(super) fn store_loaded(image: String, lists: Lists) {
    keep(
        &mut LISTS.lock(),
        Known {
            image,
            lists,
            is_new: false,
        },
    );
}

// Returns the text for the disk when the disk has another one.
pub(super) fn update(image: &str, program: u64, seen: Reads) -> Option<String> {
    let mut all = LISTS.lock();
    let old = all.iter().position(|known| known.image == image);
    let mut known = old.map_or_else(
        || Known {
            image: String::from(image),
            lists: Lists::default(),
            is_new: false,
        },
        |index| all.remove(index),
    );
    if known
        .lists
        .get(program)
        .is_none_or(|list| seen.differs(list))
    {
        known.lists.put(program, seen);
        known.is_new = true;
    }
    let text = known.is_new.then(|| known.lists.text());
    keep(&mut all, known);
    text
}

// The disk has this text now.
pub(super) fn is_saved(image: &str, text: &str) {
    let mut all = LISTS.lock();
    if let Some(known) = all.iter_mut().find(|known| known.image == image) {
        known.is_new &= known.lists.text() != text;
    }
}

pub(super) fn file_of(image: &str) -> String {
    let mut path = String::with_capacity(image.len() + 6);
    path.push_str(image);
    path.push_str(".reads");
    path
}

// `image` begins with the name of its volume, like `/vol0/cranos/images/first.img`.
pub(super) fn volume_of(image: &str) -> &str {
    image.split('/').nth(1).unwrap_or_default()
}

// The lists beside the image. `None`: nobody can read them now.
pub(super) async fn lists_on_disk(image: &str) -> Option<Lists> {
    let (vol, file) = (volume_of(image), file_of(image));
    let text = if active_service_vol(vol).is_some() {
        read_file_later(String::from(vol), file, 0, MAX_VFS_BULK_PAYLOAD_BYTES)
            .await
            .ok()
    } else if matches!(direct_read(vol), Direct::Now) {
        let path = file.strip_prefix('/')?.replacen('/', ":/", 1);
        read_later(|| crate::ext4::read_file_all(&path, MAX_VFS_BULK_PAYLOAD_BYTES))
            .await
            .ok()
    } else {
        return None;
    };
    let lists = text.and_then(|text| Lists::from_text(core::str::from_utf8(&text).ok()?));
    Some(lists.unwrap_or_default())
}
