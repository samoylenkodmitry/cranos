//! Pictures of the Linux programs in the catalog. Each image holds the pictures of its programs.
//!
//! They come from the disk one by one beside the desktop. A program shows the first letter of its
//! name until then, and also without a picture.

use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_tail_apps_pol_hotpath::{
    sorted_keys_contains, write_icon_filename_into, write_program_icon_name_into,
};
use cranos_runtime::linux_app::{Entry, image_disk};
use cranos_shell::icons::AppIcon;
use cranos_shell::picture::Picture;

use crate::live_window;
use crate::read_later::{Look, read_later};
use crate::sync::SpinMutex;

// Times between a change and the looks at the images. The storage service can still hold a part of
// a new image, so the first look can fail.
const LOOKS_NS: [u64; 3] = [0, 5_000_000_000, 30_000_000_000];

// Image and program.
type Key = (String, String);

fn key_of(entry: &Entry) -> Key {
    (String::from(entry.image()), String::from(entry.program()))
}

struct Shelf {
    pictures: Vec<(Key, Picture)>,
    // Programs for the present look.
    wanted: Vec<Key>,
    // Times of the next looks.
    looks: Vec<u64>,
    // The last look could not read an image.
    failed: bool,
    changed: bool,
}

impl Shelf {
    fn find_picture_idx(&self, image: &str, program: &str) -> Result<usize, usize> {
        self.pictures.binary_search_by(|((img, prog), _)| {
            (img.as_str(), prog.as_str()).cmp(&(image, program))
        })
    }
}

static SHELF: SpinMutex<Shelf> = SpinMutex::new(Shelf {
    pictures: Vec::new(),
    wanted: Vec::new(),
    looks: Vec::new(),
    failed: false,
    changed: false,
});

type IconLookResult = (Key, Result<Option<Vec<u8>>, String>);

// The file of a picture. An image without this file gives `None`.
static LOOK: SpinMutex<Look<IconLookResult>> = SpinMutex::new(Look::new());

/// Reads the pictures again, because the catalog or an image changed.
pub fn look_again() {
    let now = crate::cpu::now_nanos();
    SHELF.lock().looks = LOOKS_NS.map(|wait| now + wait).to_vec();
}

/// Looks once more after a failed look. The launcher calls this when it opens.
pub fn retry() {
    let mut shelf = SHELF.lock();
    if core::mem::take(&mut shelf.failed) && shelf.looks.is_empty() {
        shelf.looks.push(0);
    }
}

/// One step of a look. Returns `true` at the end of a look that found a change.
pub fn step() -> bool {
    let mut look = LOOK.lock();
    let Some((key, file)) = look.poll() else {
        if look.is_running() {
            return false;
        }
        let mut shelf = SHELF.lock();
        let Some(key) = shelf.wanted.pop() else {
            if shelf
                .looks
                .first()
                .is_some_and(|&at| at <= crate::cpu::now_nanos())
            {
                shelf.looks.remove(0);
                let catalog = live_window::catalog();
                let mut keys = Vec::with_capacity(catalog.len());
                for entry in catalog.iter() {
                    keys.push(key_of(entry));
                }
                keys.sort();
                keys.dedup();
                let before = shelf.pictures.len();
                shelf
                    .pictures
                    .retain(|(key, _)| sorted_keys_contains(&keys, key));
                shelf.changed |= shelf.pictures.len() != before;
                shelf.wanted = keys;
                shelf.failed = false;
            }
            return core::mem::take(&mut shelf.changed);
        };
        look.start(async move {
            let disk = image_disk(&key.0);
            let mut name = String::with_capacity(key.1.len() + 24);
            write_icon_filename_into(&key.1, &mut name);
            let file = read_later(|| crate::ext4::read_container_app_file(&disk, &name)).await;
            (key, file)
        });
        return false;
    };
    let picture = match file {
        Ok(Some(file)) => Picture::from_file(&file).map(Some).ok_or(()),
        Ok(None) => Ok(None),
        Err(_) => Err(()),
    };
    let mut shelf = SHELF.lock();
    match picture {
        Ok(Some(new)) => match shelf.find_picture_idx(&key.0, &key.1) {
            Ok(idx) => {
                if !shelf.pictures[idx].1.is_same(&new) {
                    shelf.pictures[idx].1 = new;
                    shelf.changed = true;
                }
            }
            Err(pos) => {
                shelf.pictures.insert(pos, (key, new));
                shelf.changed = true;
            }
        },
        Ok(None) => {
            if let Ok(idx) = shelf.find_picture_idx(&key.0, &key.1) {
                shelf.pictures.remove(idx);
                shelf.changed = true;
            }
        }
        // The picture stays until a look succeeds.
        Err(()) => shelf.failed = true,
    }
    false
}

/// Icon of a catalog entry, or the first letter of `label`.
pub fn icon(entry: Option<usize>, label: &str) -> AppIcon {
    let catalog = live_window::catalog();
    entry
        .and_then(|index| catalog.get(index))
        .and_then(|entry| {
            let shelf = SHELF.lock();
            let idx = shelf
                .find_picture_idx(entry.image(), entry.program())
                .ok()?;
            Some(shelf.pictures[idx].1.clone())
        })
        .map_or_else(|| AppIcon::Letter(String::from(label)), AppIcon::Picture)
}

/// Programs with a picture as `image/program`, for `/desktop`.
pub fn names() -> Vec<String> {
    let shelf = SHELF.lock();
    let mut out = Vec::with_capacity(shelf.pictures.len());
    for ((image, program), _) in &shelf.pictures {
        let mut s = String::with_capacity(image.len() + 1 + program.len());
        write_program_icon_name_into(image, program, &mut s);
        out.push(s);
    }
    out
}
