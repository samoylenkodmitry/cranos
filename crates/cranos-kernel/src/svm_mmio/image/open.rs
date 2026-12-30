use alloc::string::String;
use alloc::sync::Arc;

use crate::ext4::OpenFile;
use crate::read_later::read_later;
use crate::sync::SpinMutex;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    extract_valid_img_name, write_ext4_image_path_into, write_storage_image_path_into,
};
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_joined_3, format_joined_5, format_mmio_image_err, format_mmio_op_stat_failed_err,
    format_mmio_op_stat_status_err,
};

use super::GuestDiskFile;
use super::lease::OpenImage;
use super::source::ImageSource;

impl GuestDiskFile {
    pub fn ext4(file: OpenFile) -> Self {
        Self {
            len: file.size(),
            source: ImageSource::Ext4(Arc::new(SpinMutex::new(file))),
            path: None,
            start: None,
            lease: None,
        }
    }

    pub fn ext4_with_path(file: OpenFile, path: &str) -> Self {
        let path = Some(file.path_with_volume(path));
        Self {
            path,
            ..Self::ext4(file)
        }
    }

    /// Opens a guest container image path, falling back to `storage-service` `/<vol>/cranos/images/`.
    pub fn open(path: &str) -> Result<Self, String> {
        Self::open_checked(path, None)
    }

    /// Opens an image while the desktop goes on. See [`Self::open`].
    pub async fn open_later(path: &str) -> Result<Self, String> {
        read_later(|| Self::open(path)).await
    }

    /// Opens a guest container image path while preserving ext4 I/O errors, `storage-service`
    /// `OP_STAT` failures, and unavailable-storage diagnostics instead of misreporting them as a
    /// confirmed missing image.
    pub fn open_checked(path: &str, storage_err: Option<&str>) -> Result<Self, String> {
        let ext4_err = match OpenFile::open(path) {
            Ok(file) => {
                let path = Some(file.path_with_volume(path));
                return Ok(Self {
                    path,
                    ..Self::ext4(file)
                });
            }
            Err(err) => err,
        };
        let ext4_confirmed_absent = matches!(
            ext4_err,
            "path not found" | "path not found on any mounted ext4 volume"
        );
        let no_ext4_volumes = ext4_err == "no ext4 NVMe volumes mounted";
        if !ext4_confirmed_absent && !no_ext4_volumes {
            return Err(format_joined_5(
                "cannot open container image ",
                path,
                ": ",
                ext4_err,
                "",
            ));
        }
        let img_name = extract_valid_img_name(path);
        let snap = crate::storage_bridge::snapshot_status();
        let mut storage_uncertain: Option<String> = None;
        let mut probed_any_storage_partition = false;
        let mut path_buf = String::with_capacity(64);
        let mut alt_path = String::with_capacity(64);

        for p in &snap.partitions {
            if p.esp {
                continue;
            }
            match p.owner {
                "storage_service" => {
                    let Some(img_name) = img_name else {
                        continue;
                    };
                    if !crate::storage_bridge::is_service_ready() {
                        if storage_uncertain.is_none() {
                            storage_uncertain = Some(format_joined_3(
                                "storage-service not ready for volume '",
                                &p.vol,
                                "'",
                            ));
                        }
                        continue;
                    }
                    probed_any_storage_partition = true;
                    write_storage_image_path_into(&mut path_buf, &p.vol, img_name);
                    match crate::storage_bridge::execute_vfs2_rpc(
                        &p.vol,
                        false,
                        cranos_runtime::vfs_bridge::OP_STAT,
                        0,
                        0,
                        0,
                        0,
                        path_buf.as_bytes().to_vec(),
                    ) {
                        Ok(rep)
                            if rep.status == cranos_runtime::vfs_bridge::STATUS_OK
                                && (rep.arg1 & cranos_runtime::vfs_bridge::FLAG_IS_DIR) == 0
                                && rep.arg0 > 0 =>
                        {
                            let svc_path = core::mem::take(&mut path_buf);
                            return Ok(Self {
                                lease: Some(Arc::new(OpenImage::new(svc_path.clone())?)),
                                source: ImageSource::Service {
                                    vol: p.vol.clone(),
                                    path: svc_path.clone(),
                                },
                                len: rep.arg0,
                                path: Some(svc_path),
                                start: None,
                            });
                        }
                        Ok(rep)
                            if rep.status == cranos_runtime::vfs_bridge::STATUS_ENOENT
                                || rep.status == cranos_runtime::vfs_bridge::STATUS_ENOTDIR => {}
                        Ok(rep) if rep.status == cranos_runtime::vfs_bridge::STATUS_OK => {
                            if storage_uncertain.is_none() {
                                storage_uncertain = Some(format_joined_3(
                                    "storage-service path '",
                                    &path_buf,
                                    "' is not a regular non-empty image",
                                ));
                            }
                        }
                        Ok(rep) => {
                            if storage_uncertain.is_none() {
                                storage_uncertain =
                                    Some(format_mmio_op_stat_status_err(&path_buf, rep.status));
                            }
                        }
                        Err(st) => {
                            if storage_uncertain.is_none() {
                                storage_uncertain =
                                    Some(format_mmio_op_stat_failed_err(&path_buf, st));
                            }
                        }
                    }
                }
                "storage_mounting" | "unmounting" => {
                    if storage_uncertain.is_none() {
                        let why = crate::storage_bridge::why_silent(&p.vol);
                        storage_uncertain = Some(why.unwrap_or_else(|| {
                            format_joined_5("volume '", &p.vol, "' is ", p.owner, "")
                        }));
                    }
                }
                _ => {
                    if p.fs != "ext4" {
                        if storage_uncertain.is_none() {
                            storage_uncertain = Some(format_joined_5(
                                "volume '",
                                &p.vol,
                                "' (",
                                &p.fs,
                                ") is not mounted by storage-service",
                            ));
                        }
                    } else if let Some(img_name) = img_name {
                        write_storage_image_path_into(&mut path_buf, &p.vol, img_name);
                        write_ext4_image_path_into(&mut alt_path, &p.vol, img_name);
                        alt_path.push_str(".img");
                        match OpenFile::open(&alt_path) {
                            Ok(_) => {
                                if storage_uncertain.is_none() {
                                    storage_uncertain = Some(format_joined_3(
                                        "storage-service is unavailable for '",
                                        &path_buf,
                                        "'",
                                    ));
                                }
                            }
                            Err("path not found")
                            | Err("path not found on any mounted ext4 volume") => {}
                            Err(err) => {
                                if storage_uncertain.is_none() {
                                    storage_uncertain = Some(format_joined_5(
                                        "cannot probe '",
                                        &alt_path,
                                        "': ",
                                        err,
                                        "",
                                    ));
                                }
                            }
                        }
                    }
                }
            }
        }

        if let Some(reason) = storage_uncertain {
            return Err(format_mmio_image_err(
                "unavailable",
                path,
                &reason,
                storage_err,
            ));
        }
        if no_ext4_volumes && !probed_any_storage_partition {
            return Err(format_mmio_image_err(
                "lookup unavailable",
                path,
                ext4_err,
                storage_err,
            ));
        }
        Err(format_joined_3("container image not found: ", path, ""))
    }

    /// Opens an image to read a few files in it, for example the picture of a program. The App
    /// Installer writes its images to `cranos/images`. The desktop reads this folder itself until the
    /// storage service holds the volume. A guest needs [`Self::open`], because the service can take
    /// the volume while the guest runs.
    pub fn look(path: &str) -> Result<Self, String> {
        Self::open(path)
            .or_else(|reason| Self::look_itself(path).ok().map(Self::ext4).ok_or(reason))
    }

    /// Returns `true` when only the storage service can tell if this image is there. A disk without a
    /// known file system holds no image.
    pub fn needs_service(path: &str) -> bool {
        Self::look_itself(path).is_err_and(|unread| unread)
    }

    fn look_itself(path: &str) -> Result<OpenFile, bool> {
        let name = path.rsplit('/').next().unwrap_or(path);
        let mut unread = false;
        let mut ext4_path = String::with_capacity(64);
        for p in crate::storage_bridge::snapshot_status().partitions {
            if p.esp || p.fs == "unknown" {
                continue;
            }
            if p.owner != "host_ro" || p.fs != "ext4" {
                unread = true;
                continue;
            }
            write_ext4_image_path_into(&mut ext4_path, &p.vol, name);
            match OpenFile::open(&ext4_path) {
                Ok(file) => return Ok(file),
                Err(reason) => unread |= !reason.starts_with("path not found"),
            }
        }
        Err(unread)
    }
}
