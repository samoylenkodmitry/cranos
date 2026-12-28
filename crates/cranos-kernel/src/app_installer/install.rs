use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use cranos_runtime::app_config_bridge_hotpath::{InstallerJobView, write_installer_job_json};
use cranos_runtime::installer::{
    CancelDecision, InstallStage, StorageWait, display_disk_path, package_list_has_aur,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_installer_already_installing_err_into, write_installer_builder_missing_disk_err_into,
    write_installer_builder_row_into, write_installer_cannot_install_err_into,
    write_installer_containers_changed_err_into, write_installer_invalid_pkg_err_into,
    write_installer_not_built_err_into, write_installer_starting_storage_status_into,
    write_installer_stopping_err_into,
};
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::write_installing_status_for_target_into;
use cranos_runtime::linux_app::install_folder;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_install_folder_path_into, write_prefixed_str_into, write_wrapped_str_into,
};
use cranos_runtime::vfs_bridge::{ContainerMount, MountMode};

use crate::net::HttpClient;
use crate::read_later::{Look, read_later};
use crate::svm_mmio::{GuestDiskFile, ImageReplacement};
use crate::{ext4, live_window};

use super::http::answer;
use super::probe::default_autodiscovered_builder_entry;
use super::state::{
    ActiveInstall, BUILDER_AUR_MARKER, BUILDER_JOB, BUILDER_LIST_MARKER, BUILDER_NAMES_MARKER,
    BUILDER_SESSION, BuilderRun, Done, Images, InstallOptions, PACKAGE_LIST, PackageSource, Plan,
    ReadOutcome, Reads, STATE, WORK, image_path, sync_install_flags, valid_package_name,
};

/// Installs the selected package. Returns the message for the person. There is none when the page asks
/// about the container first, see [`TargetChoice::install_pressed`], and while the install reads its images.
pub fn install_selected(confirmed: bool) -> Option<String> {
    let Some(opts) = selected_options() else {
        return Some(String::from("Select an Arch or AUR package first."));
    };
    if !STATE
        .lock()
        .target
        .install_pressed(opts.source == PackageSource::Aur, confirmed)
    {
        return None;
    }
    match start_install(opts, None) {
        Ok(message) => message,
        Err(message) => Some(message),
    }
}

fn selected_options() -> Option<InstallOptions> {
    let st = STATE.lock();
    let (pkg, source) = st.search.selected.as_ref()?;
    Some(InstallOptions {
        package: pkg.clone(),
        source: *source,
        target_container: st.target.container().map(String::from),
        web: st.web,
        gpu: st.gpu,
        audio: st.audio,
        persistent_home: st.persistent_home,
        auto_clipboard: st.auto_clipboard,
    })
}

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

pub(super) fn start_install(
    opts: InstallOptions,
    client: Option<HttpClient>,
) -> Result<Option<String>, String> {
    if !valid_package_name(&opts.package) {
        let mut err = String::with_capacity(32 + opts.package.len());
        write_installer_invalid_pkg_err_into(&mut err, &opts.package);
        return Err(err);
    }
    {
        let st = STATE.lock();
        let waits = st.storage_wait.as_ref().map(|wait| &wait.package);
        if let Some(package) = waits.or(st.reads.as_ref().map(|reads| &reads.package)) {
            let mut err = String::with_capacity(24 + package.len());
            write_installer_already_installing_err_into(&mut err, package);
            return Err(err);
        }
        if let Some(cur) = st.lifecycle.active() {
            if cur.stage == InstallStage::Cancelling {
                let mut err = String::with_capacity(72 + cur.package.len());
                write_installer_stopping_err_into(&mut err, &cur.package);
                return Err(err);
            }
            let mut err = String::with_capacity(24 + cur.package.len());
            write_installer_already_installing_err_into(&mut err, &cur.package);
            return Err(err);
        }
    }
    let plan = Plan::new(&opts)?;
    let job_id = getrandom::u64()
        .map_err(|_| "no random number for the install")?
        .max(1);
    let (package, started_ns) = (opts.package.clone(), crate::cpu::now_nanos());
    if (plan.in_use() || opts.source == PackageSource::Aur || plan.needs_storage_service)
        && !crate::storage_bridge::is_service_ready()
    {
        crate::tools::start_storage_service_vm()?;
        let mut status = String::with_capacity(56 + package.len());
        write_installer_starting_storage_status_into(&mut status, &package);
        let mut st = STATE.lock();
        st.search.status = status.clone();
        st.search.error = None;
        st.storage_wait = Some(StorageWait {
            job_id,
            package,
            started_ns,
            payload: opts,
        });
        sync_install_flags(&st);
        return Ok(Some(status));
    }
    {
        let mut st = STATE.lock();
        st.reads = Some(Reads {
            job_id,
            package,
            started_ns,
            client,
        });
        sync_install_flags(&st);
    }
    WORK.lock().start(async move {
        let images = read_later(|| read_images(&opts, &plan)).await;
        Done::Read(Box::new(ReadOutcome { opts, plan, images }))
    });
    Ok(None)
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

pub(super) fn start_builder(
    mut opts: InstallOptions,
    plan: Plan,
    images: Images,
) -> Result<String, String> {
    if Plan::new(&opts)? != plan {
        let mut err = String::with_capacity(72 + opts.package.len());
        write_installer_containers_changed_err_into(&mut err, &opts.package);
        return Err(err);
    }
    let in_use = plan.in_use();
    let Plan {
        out_vol,
        image,
        target,
        used,
        ..
    } = plan;
    let Images {
        builder,
        packages,
        aur,
        without_gpu,
    } = images;
    opts.gpu &= !without_gpu;

    let replaces = ImageReplacement::new(&image_path(&out_vol, &image)).map_err(|e| {
        let mut err = String::with_capacity(20 + opts.package.len() + e.len());
        write_installer_cannot_install_err_into(&mut err, &opts.package, &e);
        err
    })?;
    // The builder repeats this number in its result.
    let job_id = replaces.id();
    // The settings of an existing container replace the choices for a new one.
    let choice = |chosen: bool| chosen && target.is_none();
    let mut job_json = String::with_capacity(256 + packages.as_ref().map_or(0, String::len));
    write_installer_job_json(
        &mut job_json,
        &InstallerJobView {
            job_id,
            package: &opts.package,
            source: opts.source.as_str(),
            image: &image,
            programs: &used.programs,
            add: target.is_some(),
            installed: packages.as_deref(),
            web: choice(opts.web) || used.web,
            gpu: choice(opts.gpu) || used.venus,
            gpu_in_use: used.venus,
            audio: choice(opts.audio) || used.audio,
        },
    );

    // The guest gets no other right from its row in the catalog.
    let mut row = String::with_capacity(
        builder.image().len() + builder.program().len() + builder.label.len() + 8,
    );
    write_installer_builder_row_into(&mut row, builder.image(), builder.program(), &builder.label);
    let mut guest = cranos_runtime::linux_app::parse(row.as_bytes())?
        .pop()
        .ok_or("the pkgbuilder row is empty")?;
    guest.allow_grants = false;
    guest.memory_mib = builder.memory_mib.max(8192);
    guest.vcpus = builder.vcpus.max(4);
    let folder_name = install_folder(job_id);
    let mut host_path = String::with_capacity(out_vol.len() + folder_name.len() + 18);
    write_install_folder_path_into(&mut host_path, &out_vol, &folder_name);
    guest.mounts.push(ContainerMount {
        alias: String::from("pkgout"),
        host_path,
        mode: MountMode::ReadWrite,
    });
    let started = crate::tools::start_builder_guest(
        guest,
        (String::from("open/craninst.json"), job_json.into_bytes()),
        BuilderRun::new(job_id),
    );
    if started.starts_with("error:") {
        let mut err = String::with_capacity(38 + started.len());
        write_prefixed_str_into(&mut err, "Failed to start pkgbuilder container: ", &started);
        return Err(err);
    }
    let session_id = if BUILDER_JOB.load(Ordering::Acquire) == job_id {
        BUILDER_SESSION.load(Ordering::Acquire)
    } else {
        0
    };

    let again = if aur && in_use {
        " It builds the AUR packages of this container again."
    } else {
        ""
    };
    let target_pair = target.as_ref().map(|t| (image.as_str(), t.label.as_str()));
    let place_len = target_pair.map_or(22, |(img, lbl)| img.len() + lbl.len() + 10);
    let mut msg = String::with_capacity(40 + opts.package.len() + place_len + again.len());
    write_installing_status_for_target_into(
        &mut msg,
        &opts.package,
        opts.source.label(),
        target_pair,
        again,
    );
    let package = opts.package.clone();
    let started_ns = crate::cpu::now_nanos();
    let active = Arc::new(ActiveInstall {
        opts,
        out_vol,
        image,
        target,
        replaces,
        without_gpu,
        session_id,
    });
    let mut st = STATE.lock();
    if let Err(err) = st.lifecycle.begin(job_id, package, started_ns, active) {
        drop(st);
        if session_id != 0 {
            crate::tools::close_guest(session_id, true);
        }
        return Err(err);
    }
    st.search.status = msg.clone();
    st.search.error = None;
    sync_install_flags(&st);
    Ok(msg)
}

/// Requests job-scoped cancellation of the active package install for exact `job_id`.
///
/// The image lock stays reserved until the cancelled builder guest exits and cleanup finishes.
/// Rejected when `job_id` is zero/mismatched or once publication has started (`InstallStage::Publishing`).
pub fn cancel_install(job_id: u64) -> Result<String, String> {
    let decision = {
        let mut st = STATE.lock();
        if let Some(package) = StorageWait::cancel(&mut st.storage_wait, job_id) {
            let mut msg = String::with_capacity(24 + package.len());
            write_wrapped_str_into(&mut msg, "Cancelled install of '", &package, "'");
            st.target.install_ended();
            st.search.status = msg.clone();
            sync_install_flags(&st);
            return Ok(msg);
        }
        if let Some(reads) = st.reads.take_if(|reads| reads.job_id == job_id) {
            let mut msg = String::with_capacity(24 + reads.package.len());
            write_wrapped_str_into(&mut msg, "Cancelled install of '", &reads.package, "'");
            st.search.status = msg.clone();
            sync_install_flags(&st);
            drop(st);
            *WORK.lock() = Look::new();
            if let Some(client) = reads.client {
                answer(client, Err(msg.clone()));
            }
            return Ok(msg);
        }
        let res = st.lifecycle.request_cancel(job_id)?;
        let stop_msg = if let CancelDecision::StopBuilder { ref package, .. } = res {
            let mut status = String::with_capacity(28 + package.len());
            write_wrapped_str_into(&mut status, "Cancelling install of '", package, "'...");
            st.search.status = status.clone();
            st.search.error = None;
            Some(status)
        } else {
            None
        };
        (res, stop_msg)
    };
    match decision {
        (
            CancelDecision::StopBuilder {
                job_id,
                package: _,
                payload,
            },
            stop_msg,
        ) => {
            let session_id = if payload.session_id != 0 {
                payload.session_id
            } else if BUILDER_JOB.load(Ordering::Acquire) == job_id {
                BUILDER_SESSION.load(Ordering::Acquire)
            } else {
                0
            };
            if session_id != 0 {
                crate::tools::close_guest(session_id, true);
            }
            Ok(stop_msg.expect("stop_msg populated for StopBuilder"))
        }
        (CancelDecision::AlreadyCancelling { package, .. }, _) => {
            let mut msg = String::with_capacity(36 + package.len());
            write_wrapped_str_into(
                &mut msg,
                "Already cancelling install of '",
                &package,
                "'...",
            );
            Ok(msg)
        }
    }
}
