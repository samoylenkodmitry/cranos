use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::app_model::{ContainerTarget, add_app_to_container};
use cranos_runtime::installer::{
    ExitDecision, InstallStage, StorageWait, StorageWaitStep, unpack_progress,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    BuilderReceiptOutcome, parse_builder_receipt_json, write_installer_added_no_app_ok_into,
    write_installer_cfg_reject_err_into, write_installer_cfg_update_failed_err_into,
    write_installer_no_result_err_into, write_installer_not_in_container_err_into,
};
use cranos_runtime::linux_app::{
    InstalledEntry, format_catalog, install_folder, is_install_folder, package_app,
    register_install,
};
use cranos_runtime::ui_apps_drvhost_hotpath::{
    InstallerCatalogRowSpec, write_install_complete_notice_into, write_install_folder_path_into,
    write_installer_catalog_row_into, write_joined2_into, write_prefixed_str_into,
    write_suffixed_str_into, write_wrapped_str_into,
};

use crate::net::HttpClient;
use crate::read_later::read_later;
use crate::storage_bridge::GuestFolder;
use crate::{live_window, system_config};

use super::http::answer;
use super::install::{start_builder, start_install};
use super::state::{
    ActiveInstall, BUILDER_ABORTED_JOB, BUILDER_JOB, BUILDER_PROGRESS, Done, INSTALL_ACTIVE,
    INSTALL_POLL_PENDING, InstallOptions, MAX_LEFT_FILES, PackageSource, ReadOutcome, STATE, WORK,
    image_path, images_dir, sync_install_flags,
};

struct ParsedReceipt {
    program: Option<String>,
    label: Option<String>,
}

async fn read_receipt(
    folder: &GuestFolder,
    package: &str,
    job_id: u64,
) -> Result<ParsedReceipt, String> {
    let raw = folder.read_text("CRANINST.OK", 4096).await.map_err(|e| {
        let mut err = String::with_capacity(40 + e.len());
        write_installer_no_result_err_into(&mut err, &e);
        err
    })?;
    let mut program = String::new();
    let mut label = String::new();
    let mut err_buf = String::new();
    match parse_builder_receipt_json(
        &raw,
        package,
        job_id,
        &mut program,
        &mut label,
        &mut err_buf,
    ) {
        BuilderReceiptOutcome::Ok {
            has_program,
            has_label,
        } => Ok(ParsedReceipt {
            program: has_program.then_some(program),
            label: has_label.then_some(label),
        }),
        BuilderReceiptOutcome::BrokenJson => Err(String::from("the builder left a broken result")),
        BuilderReceiptOutcome::WrongInstall => Err(String::from(
            "the builder left the result of another install",
        )),
        BuilderReceiptOutcome::BuildFailed => Err(err_buf),
    }
}

/// Returns `true` when an active install's displayed stage, count, or elapsed second changed.
pub fn poll_progress_ui_tick(now_ns: u64) -> bool {
    if !INSTALL_POLL_PENDING.load(Ordering::Acquire) {
        return false;
    }
    let mut st = STATE.lock();
    let Some(job_id) = st.lifecycle.active().map(|j| j.job_id) else {
        let waits = st
            .storage_wait
            .as_ref()
            .map(|w| (w.job_id, InstallStage::StartingStorage, w.started_ns));
        let reads = || {
            st.reads
                .as_ref()
                .map(|r| (r.job_id, InstallStage::Starting, r.started_ns))
        };
        let tick = waits
            .or_else(reads)
            .map_or((0, 0, 0, 0), |(job_id, stage, started_ns)| {
                (
                    job_id,
                    stage as u8,
                    0,
                    now_ns.saturating_sub(started_ns) / 1_000_000_000,
                )
            });
        return core::mem::replace(&mut st.last_ui_tick, tick) != tick;
    };
    if BUILDER_JOB.load(Ordering::Acquire) == job_id {
        let (stage, count) = unpack_progress(BUILDER_PROGRESS.load(Ordering::Acquire));
        st.lifecycle.update_progress(job_id, stage, count);
    }
    let Some(job) = st.lifecycle.active() else {
        return false;
    };
    let elapsed_secs = now_ns.saturating_sub(job.started_ns) / 1_000_000_000;
    let tick = (job.job_id, job.stage as u8, job.item_count, elapsed_secs);
    if st.last_ui_tick != tick {
        st.last_ui_tick = tick;
        true
    } else {
        false
    }
}

fn show_start(started: Result<String, String>, client: Option<HttpClient>) -> Option<String> {
    if let Some(client) = client {
        answer(client, started);
        return None;
    }
    Some(started.unwrap_or_else(|error| {
        let mut st = STATE.lock();
        st.search.status = String::new();
        st.search.error = Some(error.clone());
        error
    }))
}

/// Goes on with the install: the storage service, the look at the images, the builder guest and the end.
/// The end either discards a cancelled build, also with a result of the builder, or moves the new image
/// into place and updates `LINUX.CFG` and the launcher. Returns a message for the person.
pub fn poll_install_completion() -> Option<String> {
    if !INSTALL_POLL_PENDING.load(Ordering::Acquire) {
        return None;
    }
    let ready = crate::storage_bridge::is_service_ready();
    let running = crate::tools::is_storage_service_running();
    let step = {
        let mut st = STATE.lock();
        let step = StorageWait::step(
            &mut st.storage_wait,
            ready,
            running,
            crate::cpu::now_nanos(),
        );
        sync_install_flags(&st);
        step
    };
    let started = match step {
        StorageWaitStep::Wait => None,
        StorageWaitStep::Install(opts) => start_install(opts, None).transpose(),
        StorageWaitStep::Failed(error) => Some(Err(error)),
    };
    if let Some(started) = started {
        if started.is_err() {
            STATE.lock().target.install_ended();
        }
        return show_start(started, None);
    }
    let mut work = WORK.lock();
    if work.is_running() {
        let done = work.poll()?;
        drop(work);
        return match done {
            Done::Read(read) => {
                let ReadOutcome { opts, plan, images } = *read;
                let client = {
                    let mut st = STATE.lock();
                    let client = st.reads.take().and_then(|reads| reads.client);
                    sync_install_flags(&st);
                    client
                };
                show_start(
                    images.and_then(|images| start_builder(opts, plan, images)),
                    client,
                )
            }
            Done::Ended {
                job_id,
                message,
                error,
            } => {
                let mut st = STATE.lock();
                let _ = st.lifecycle.finish_cleanup(job_id);
                st.target.install_ended();
                st.target_cache = None;
                st.search.status = message.clone();
                st.search.error = error;
                sync_install_flags(&st);
                Some(match &st.search.error {
                    Some(error) => {
                        let mut out = String::with_capacity(16 + error.len());
                        write_prefixed_str_into(&mut out, "Install failed: ", error);
                        out
                    }
                    None => message,
                })
            }
        };
    }
    let decision = {
        let mut st = STATE.lock();
        let Some(job_id) = st.lifecycle.active().map(|j| j.job_id) else {
            let idle =
                st.storage_wait.is_none() && st.reads.is_none() && st.last_ui_tick == (0, 0, 0, 0);
            if idle {
                INSTALL_ACTIVE.store(false, Ordering::Release);
                INSTALL_POLL_PENDING.store(false, Ordering::Release);
            }
            return None;
        };
        let running = BUILDER_JOB.load(Ordering::Acquire) == job_id;
        if running {
            let (stage, count) = unpack_progress(BUILDER_PROGRESS.load(Ordering::Acquire));
            st.lifecycle.update_progress(job_id, stage, count);
        }
        let aborted = BUILDER_ABORTED_JOB.load(Ordering::Acquire) == job_id;
        st.lifecycle.poll_exit(running, aborted)
    };
    match decision {
        ExitDecision::Wait => {}
        ExitDecision::CleanUpCancelled {
            job_id,
            package,
            payload,
        } => work.start(async move {
            remove_install_folders(&payload.out_vol).await;
            let mut message = String::with_capacity(24 + package.len());
            write_wrapped_str_into(&mut message, "Cancelled install of '", &package, "'");
            Done::Ended {
                job_id,
                message,
                error: None,
            }
        }),
        ExitDecision::Publish { job_id, payload } => work.start(async move {
            let result = finish_install(&payload).await;
            remove_install_folders(&payload.out_vol).await;
            let (message, error) = match result {
                Ok(message) => (message, None),
                Err(error) => {
                    let mut msg = String::with_capacity(24 + payload.opts.package.len());
                    write_wrapped_str_into(
                        &mut msg,
                        "Install failed for '",
                        &payload.opts.package,
                        "'",
                    );
                    (msg, Some(error))
                }
            };
            Done::Ended {
                job_id,
                message,
                error,
            }
        }),
    }
    None
}

async fn finish_install(active: &ActiveInstall) -> Result<String, String> {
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

async fn remove_install_folders(out_vol: &str) {
    let images = images_dir(out_vol);
    let list = read_later(|| crate::storage_bridge::try_list_dir_live(&images)).await;
    let Some(Ok(entries)) = list else {
        return;
    };
    let mut path = String::with_capacity(images.len() + 32);
    for entry in entries
        .iter()
        .filter(|e| e.is_dir && is_install_folder(&e.name))
    {
        write_joined2_into(&mut path, &images, "/", &entry.name);
        if let Err(error) = GuestFolder::new(out_vol, path.clone())
            .remove(MAX_LEFT_FILES)
            .await
        {
            crate::kprintln!("[installer] cannot remove {path}: {error}");
        }
    }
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
