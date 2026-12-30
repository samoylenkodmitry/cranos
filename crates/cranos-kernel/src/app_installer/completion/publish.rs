use alloc::string::String;

use cranos_runtime::app_model::{ContainerTarget, add_app_to_container};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_installer_added_no_app_ok_into, write_installer_cfg_reject_err_into,
    write_installer_cfg_update_failed_err_into, write_installer_not_in_container_err_into,
};
use cranos_runtime::linux_app::{
    InstalledEntry, format_catalog, install_folder, package_app, register_install,
};
use cranos_runtime::ui_apps_drvhost_hotpath::{
    InstallerCatalogRowSpec, write_install_complete_notice_into, write_install_folder_path_into,
    write_installer_catalog_row_into, write_prefixed_str_into, write_suffixed_str_into,
};

use crate::storage_bridge::GuestFolder;
use crate::{live_window, system_config};

use super::super::state::{ActiveInstall, InstallOptions, PackageSource, image_path};
use super::receipt::read_receipt;

pub(super) async fn finish_install(active: &ActiveInstall) -> Result<String, String> {
    let ActiveInstall {
        opts,
        out_vol,
        image,
        target,
        replaces,
        without_gpu,
        session_id: _,
    } = active;
    let folder_name = install_folder(replaces.id());
    let mut path = String::with_capacity(out_vol.len() + folder_name.len() + 18);
    write_install_folder_path_into(&mut path, out_vol, &folder_name);
    let folder = GuestFolder::new(out_vol, path);
    let receipt = read_receipt(&folder, &opts.package, replaces.id()).await?;
    // A dictionary has no application, so the catalog gets no entry.
    let app = match receipt.program.as_deref().unwrap_or(&opts.package) {
        "" => None,
        program => {
            let label = receipt.label.as_deref().unwrap_or(&opts.package);
            let (program, label) = package_app(&opts.package, program, label)?;
            let new_container_entry = match target {
                Some(target) => {
                    target.check_can_add_app()?;
                    None
                }
                None => Some(new_entry(opts, out_vol, image, &program, &label)?),
            };
            Some((program, label, new_container_entry))
        }
    };
    if let Some((program, label, entry)) = &app {
        // A full catalog or conflict must stop the install before the image changes.
        let mut next = live_window::catalog().to_vec();
        match target {
            Some(target) => {
                let saved = system_config::snapshot();
                add_app_to_container(&mut next, &saved, target, program, label)?;
            }
            None => {
                if let Some(entry) = entry {
                    register_install(&mut next, entry.clone());
                }
            }
        }
        format_catalog(&next).map_err(|e| {
            let mut err = String::with_capacity(40 + e.len());
            write_installer_cfg_reject_err_into(&mut err, e);
            err
        })?;
    }
    // The new image has the programs of all entries that use the old one. The entries work before
    // and after the move, so a power loss needs no repair.
    let mut img_file = String::with_capacity(image.len() + 4);
    write_suffixed_str_into(&mut img_file, image, ".img");
    folder
        .publish(&img_file, &image_path(out_vol, image))
        .await?;
    let Some((program, label, entry)) = app else {
        let mut ok = String::with_capacity(56 + opts.package.len() + image.len());
        write_installer_added_no_app_ok_into(&mut ok, &opts.package, image);
        return Ok(ok);
    };
    let done = match target {
        Some(target) => {
            let added = system_config::register_installed_in_container(target, &program, &label)
                .map_err(|e| {
                    let mut err = String::with_capacity(48 + image.len() + e.len());
                    write_installer_cfg_update_failed_err_into(&mut err, image, &e);
                    err
                })?;
            join_container_profile(
                &added.profile_id,
                &target.image,
                &program,
                matches!(added.installed, InstalledEntry::Added(_)),
            )
            .map_err(|e| {
                let mut err =
                    String::with_capacity(52 + program.len() + target.label.len() + e.len());
                write_installer_not_in_container_err_into(&mut err, &program, &target.label, &e);
                err
            })?;
            added.installed
        }
        None => system_config::register_installed_entry(
            entry.expect("new container install must construct a catalog entry"),
        )
        .map_err(|e| {
            let mut err = String::with_capacity(48 + image.len() + e.len());
            write_installer_cfg_update_failed_err_into(&mut err, image, &e);
            err
        })?,
    };
    // The author of an AUR package chooses the label.
    let aur_pkg = matches!(opts.source, PackageSource::Aur).then_some(opts.package.as_str());
    let (done_label, kept) = match &done {
        InstalledEntry::Added(label) => (label.as_str(), false),
        InstalledEntry::Kept(label) => (label.as_str(), true),
    };
    let mut notice = String::with_capacity(96 + done_label.len() + opts.package.len());
    write_install_complete_notice_into(&mut notice, done_label, aur_pkg, kept, *without_gpu);
    Ok(notice)
}

fn new_entry(
    opts: &InstallOptions,
    out_vol: &str,
    image: &str,
    program: &str,
    label: &str,
) -> Result<cranos_runtime::linux_app::Entry, String> {
    let mut row =
        String::with_capacity(image.len() + program.len() + label.len() + out_vol.len() + 64);
    write_installer_catalog_row_into(
        &mut row,
        &InstallerCatalogRowSpec {
            image,
            program,
            label,
            out_vol,
            web: opts.web,
            audio: opts.audio,
            gpu: opts.gpu,
            auto_clipboard: opts.auto_clipboard,
            persistent_home: opts.persistent_home,
        },
    );
    cranos_runtime::linux_app::parse(row.as_bytes())?
        .pop()
        .ok_or_else(|| String::from("empty catalog row"))
}

fn join_container_profile(
    profile_id: &str,
    image: &str,
    program: &str,
    added: bool,
) -> Result<(), String> {
    let assigned = ContainerTarget::Assigned(String::from(profile_id));
    let Some(mut app) = crate::app_registry::find_linux_install_app(image, program) else {
        let mut err = String::with_capacity(30 + program.len());
        write_prefixed_str_into(&mut err, "the launcher has no entry for ", program);
        return Err(err);
    };
    if system_config::joins_container_app(&app, &assigned, added) {
        app.container_target = assigned;
        system_config::apply_change(system_config::ConfigChange::UpsertApp(app))?;
        crate::app_registry::refresh();
    }
    Ok(())
}
