use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use cranos_runtime::app_config_bridge_hotpath::{InstallerJobView, write_installer_job_json};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    write_installer_builder_row_into, write_installer_cannot_install_err_into,
    write_installer_containers_changed_err_into,
};
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::write_installing_status_for_target_into;
use cranos_runtime::linux_app::install_folder;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_install_folder_path_into, write_prefixed_str_into,
};
use cranos_runtime::vfs_bridge::{ContainerMount, MountMode};

use crate::svm_mmio::ImageReplacement;

use super::super::state::{
    ActiveInstall, BUILDER_JOB, BUILDER_SESSION, BuilderRun, Images, InstallOptions, Plan, STATE,
    image_path, sync_install_flags,
};

pub(in crate::app_installer) fn start_builder(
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
