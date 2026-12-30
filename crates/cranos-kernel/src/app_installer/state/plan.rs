use alloc::string::String;

use cranos_runtime::app_model::ContainerProfile;
use cranos_runtime::home_volume::{HomeVolumePlan, plan_home_volumes};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::is_valid_arch_package_name;
use cranos_runtime::linux_app::{ImageUse, package_image, plan_install};
use cranos_runtime::ui_apps_drvhost_hotpath::{write_image_path_into, write_images_dir_into};

use crate::{live_window, system_config};

use super::model::InstallOptions;

#[derive(Clone, PartialEq, Eq)]
pub(in crate::app_installer) struct Plan {
    pub(in crate::app_installer) out_vol: String,
    pub(in crate::app_installer) home_error: Option<String>,
    pub(in crate::app_installer) needs_storage_service: bool,
    pub(in crate::app_installer) image: String,
    pub(in crate::app_installer) target: Option<ContainerProfile>,
    pub(in crate::app_installer) used: ImageUse,
}

impl Plan {
    pub(in crate::app_installer) fn new(opts: &InstallOptions) -> Result<Self, String> {
        let target = match opts.target_container.as_deref() {
            Some(wanted) => Some(crate::app_registry::install_target_profile(wanted)?),
            None => None,
        };
        let added = target
            .as_ref()
            .map(|t| t.added_entry("app", "App"))
            .transpose()?;
        let image = target
            .as_ref()
            .map_or_else(|| package_image(&opts.package), |t| t.image.clone());
        let used = plan_install(&live_window::catalog(), &image, added.as_ref())?;
        let home_plan = home_volume_plan();
        let out_vol = home_plan.preferred_vol_or("vol0");
        let needs_storage_service = home_plan
            .preferred
            .as_ref()
            .is_some_and(|v| v.ntfs_unchecked);
        let home_error = home_plan
            .preferred
            .is_none()
            .then(|| home_plan.unavailable_reason());
        Ok(Self {
            out_vol,
            home_error,
            needs_storage_service,
            image,
            target,
            used,
        })
    }

    pub(in crate::app_installer) fn in_use(&self) -> bool {
        self.target.is_some() || !self.used.programs.is_empty()
    }
}

pub(in crate::app_installer) fn valid_package_name(name: &str) -> bool {
    is_valid_arch_package_name(name)
}

pub(in crate::app_installer) fn home_volume_plan() -> HomeVolumePlan {
    let candidates = system_config::home_volume_candidates();
    plan_home_volumes(&candidates, 0)
}

pub(in crate::app_installer) fn preferred_native_home_vol() -> String {
    home_volume_plan().preferred_vol_or("vol0")
}

pub(in crate::app_installer) fn images_dir(out_vol: &str) -> String {
    let mut out = String::with_capacity(out_vol.len() + 15);
    write_images_dir_into(&mut out, out_vol);
    out
}

pub(in crate::app_installer) fn image_path(out_vol: &str, image: &str) -> String {
    let mut out = String::with_capacity(out_vol.len() + image.len() + 20);
    write_image_path_into(&mut out, out_vol, image);
    out
}
