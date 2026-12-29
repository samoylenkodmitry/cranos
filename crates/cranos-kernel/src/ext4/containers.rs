use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_fs::ext4::{
    DiscoveredContainerImage, NestedExt4Reader, SUPERBLOCK, inspect_container_image,
    nested_has_root_file, read_nested_app_file, read_nested_folder, read_nested_root_file,
};
use cranos_runtime::kernel_io_pass2_fs_hda_uefi_hotpath::ext4_is_valid_container_ident;
use cranos_runtime::linux_app::image_disk;
use cranos_runtime::read_later::Kept;

use crate::sync::SpinMutex;

use super::fs_ops::list_dir;
use super::open_file::OpenFile;

struct GuestDiskReader(crate::svm_mmio::GuestDiskFile);

impl NestedExt4Reader for GuestDiskReader {
    fn read_at(&mut self, offset: u64, dst: &mut [u8]) -> Result<usize, &'static str> {
        self.0.read_at(offset, dst)
    }
}

/// Reads the same data from the image of a catalog entry, also when the App Installer made it.
pub fn inspect_installed_image(image: &str) -> Result<Option<DiscoveredContainerImage>, String> {
    let path = image_disk(image);
    let file = crate::svm_mmio::GuestDiskFile::look(&path)?;
    let size = file.size();
    Ok(inspect_container_image(
        GuestDiskReader(file),
        String::from(image),
        path,
        size,
    ))
}

/// Returns `true` when the nested ext4 container image at `disk_path` ships `/vfs_ro`
/// (capable of mounting `/grants` and `/host/<alias>` via `HC_VFS_RO`).
pub fn container_image_has_vfs_ro(disk_path: &str) -> bool {
    container_image_has_root_file(disk_path, "vfs_ro")
}

/// Reads the text file `file_name` in the root directory of a container image. Returns `None` for an
/// image without this file. The text has at most 256 KiB.
pub fn read_container_root_file(
    disk_path: &str,
    file_name: &str,
) -> Result<Option<String>, String> {
    let file = crate::svm_mmio::GuestDiskFile::look(disk_path)?;
    read_nested_root_file(GuestDiskReader(file), file_name)
}

/// The names in the folder `folder` of a container image.
pub fn container_folder(disk_path: &str, folder: &str) -> Option<Vec<String>> {
    let file = crate::svm_mmio::GuestDiskFile::look(disk_path).ok()?;
    read_nested_folder(GuestDiskReader(file), folder)
}

/// Returns true when the root directory of a container image has an entry called `file_name`.
pub fn container_image_has_root_file(disk_path: &str, file_name: &str) -> bool {
    let Ok(file) = crate::svm_mmio::GuestDiskFile::look(disk_path) else {
        return false;
    };
    nested_has_root_file(GuestDiskReader(file), file_name)
}

type ImageMark = (String, Box<[u8; SUPERBLOCK]>);

static LOOKED: SpinMutex<Kept<ImageMark, Option<DiscoveredContainerImage>>> =
    SpinMutex::new(Kept::new());

/// The next look reads each image again.
pub fn forget_images() {
    LOOKED.lock().clear();
}

fn look_into_image(image: &str, path: String, size: u64) -> Option<DiscoveredContainerImage> {
    let file = OpenFile::open(&path).ok()?;
    let stamp = file.stamp().ok()?;
    let mut file = crate::svm_mmio::GuestDiskFile::ext4(file);
    let mut superblock = Box::new([0; SUPERBLOCK]);
    if file.read_at(SUPERBLOCK as u64, &mut superblock[..]).ok()? != SUPERBLOCK {
        return None;
    }
    let mark = (stamp, superblock);
    if let Some(found) = LOOKED.lock().get(&path, &mark) {
        return found.clone();
    }
    let failures = crate::read_later::failures();
    let found = inspect_container_image(
        GuestDiskReader(file),
        String::from(image),
        path.clone(),
        size,
    );
    // A part of the data can be missing, and the look comes again.
    if failures.is_some() && failures == crate::read_later::failures() {
        LOOKED.lock().put(&path, mark, found.clone());
    }
    found
}

/// Scans `vol0:/cranos/*.img` for installed CranOS Linux container ext4 images and inspects
/// their `/apps/*.sh` entrypoints and `/etc/cran-*` capability markers read-only.
pub fn discover_container_images() -> Vec<DiscoveredContainerImage> {
    let Ok(entries) = list_dir("vol0:/cranos") else {
        return Vec::new();
    };
    let mut out = Vec::new();
    for entry in entries {
        if entry.is_dir {
            continue;
        }
        let Some(stem) = entry.name.strip_suffix(".img") else {
            continue;
        };
        if !ext4_is_valid_container_ident(stem) {
            continue;
        }
        let path = image_disk(stem);
        if let Some(info) = look_into_image(stem, path, entry.size) {
            out.push(info);
        }
    }
    out.sort_by(|a, b| a.image.cmp(&b.image));
    out
}

/// Reads the file `name` in the folder `apps` of a container image. Returns `None` for an image
/// without this file. The file has at most 256 KiB.
pub fn read_container_app_file(disk_path: &str, name: &str) -> Result<Option<Vec<u8>>, String> {
    let file = crate::svm_mmio::GuestDiskFile::look(disk_path)?;
    read_nested_app_file(GuestDiskReader(file), name)
}
