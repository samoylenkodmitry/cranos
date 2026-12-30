use alloc::string::String;

use cranos_runtime::installer::{display_disk_path, package_list_has_aur};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_installer_builder_missing_disk_err_into, write_installer_not_built_err_into,
};

use crate::svm_mmio::GuestDiskFile;
use crate::{ext4, live_window};

use super::super::probe::default_autodiscovered_builder_entry;
use super::super::state::{
    BUILDER_AUR_MARKER, BUILDER_LIST_MARKER, BUILDER_NAMES_MARKER, Images, InstallOptions,
    PACKAGE_LIST, PackageSource, Plan,
};

fn find_pkgbuilder_entry() -> Option<cranos_runtime::linux_app::Entry> {
    if let Some(entry) = live_window::catalog()
        .iter()
        .find(|e| e.image() == "pkgbuilder" || e.program() == "pkgbuilder")
        .cloned()
    {
        return Some(entry);
    }
    if GuestDiskFile::open("vol0:/cranos/pkgbuilder.img").is_ok() {
        return default_autodiscovered_builder_entry();
    }
    None
}

pub(super) fn read_images(opts: &InstallOptions, plan: &Plan) -> Result<Images, String> {
    let Plan {
        out_vol,
        image,
        target,
        ..
    } = plan;
    let in_use = plan.in_use();
    let disk = cranos_runtime::linux_app::image_disk(image);
    let packages = match GuestDiskFile::open(&disk) {
        Ok(file) if file.service_volume() == Some(&**out_vol) => {
            if in_use {
                ext4::read_container_root_file(&disk, PACKAGE_LIST)?
            } else {
                None
            }
        }
        // A guest prefers an image from a host build. The installer writes to one folder only.
        Ok(_) => {
            let mut err = String::with_capacity(64 + image.len());
            write_installer_not_built_err_into(&mut err, image);
            return Err(err);
        }
        Err(error) if target.is_some() => return Err(error),
        Err(_) => None,
    };

    let builder = find_pkgbuilder_entry()
        .ok_or("Package builder (pkgbuilder.img) is not installed on this device.")?;
    let builder_disk = builder.disk();
    if GuestDiskFile::open(&builder_disk).is_err() {
        let shown = display_disk_path(Some(&builder_disk));
        let mut err = String::with_capacity(56 + shown.len());
        write_installer_builder_missing_disk_err_into(&mut err, shown);
        return Err(err);
    }
    if (opts.persistent_home || target.is_none())
        && let Some(ref home_error) = plan.home_error
    {
        return Err(home_error.clone());
    }
    // The line of an AUR package has the source `aur` after the name.
    let aur =
        opts.source == PackageSource::Aur || packages.as_deref().is_some_and(package_list_has_aur);
    // A build script of the AUR is foreign code. The storage service must keep it in its folder.
    if aur && !crate::storage_bridge::guests_stay_in_folder() {
        return Err(String::from(
            "STORAGE.CPO is too old for a package from the AUR. Install a new one.",
        ));
    }
    // An older builder ignores the names in the job. It could build the image of another package, or
    // an image without the packages that are there.
    let needed = [
        (in_use, BUILDER_LIST_MARKER),
        (!image.starts_with("pkg_"), BUILDER_NAMES_MARKER),
        (aur, BUILDER_AUR_MARKER),
    ];
    if needed
        .iter()
        .any(|&(need, file)| need && !ext4::container_image_has_root_file(&builder_disk, file))
    {
        return Err(String::from(
            "pkgbuilder.img is too old for this install. Build a new one.",
        ));
    }
    // Without a driver in the builder the new image has none, so its entry must not ask for the GPU.
    let without_gpu =
        opts.gpu && !in_use && !ext4::container_image_has_root_file(&builder_disk, "venus");
    Ok(Images {
        builder,
        packages,
        aur,
        without_gpu,
    })
}
