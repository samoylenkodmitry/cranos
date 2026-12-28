// Guest Linux/Windows/Zygote container launch, shared homes, and `run_linux_vm`.

use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_app_surface_into, write_focused_surface_into, write_prefixed_str_into,
    write_session_queued_into, write_shared_home_copied_err_into, write_surface_id_only_into,
    write_zygote_queued_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    truncate_chars_in_place, write_error_prefixed_into,
};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;

use crate::svm::OpenHandoff;

use super::build::submit_build;
use super::guest_slots::{empty_slot, free_slot, guests};
use super::schema::{
    ToolOutcome, extract_json_bool, extract_json_usize, outcome_arg_ok, outcome_arg_status_err,
};

pub fn start_guest(entry: Option<usize>, temporary: bool) -> String {
    start_guest_with_file(entry, temporary, None)
}

pub fn start_guest_with_grant(
    entry: Option<usize>,
    temporary: bool,
    grant: crate::vfs_ro::PendingGrant,
) -> String {
    start_guest_inner(
        entry,
        temporary,
        Some(OpenHandoff::LiveGrant(grant)),
        Vec::new(),
        None,
    )
}

/// Starts a closed program that must end now, also before a restart. See [`crate::kept_cards`].
pub fn wake_guest(entry: usize) -> String {
    start_guest_as(Some(entry), false, None, Vec::new(), None, true)
}

/// Starts a program that opens this address first.
pub fn start_guest_with_link(entry: usize, temporary: bool, address: String) -> String {
    start_guest_inner(
        Some(entry),
        temporary,
        Some(OpenHandoff::Link(address)),
        Vec::new(),
        None,
    )
}

fn copied(open_file: Option<(String, Vec<u8>)>) -> Option<OpenHandoff> {
    open_file.map(|(rel, bytes)| OpenHandoff::CopiedFile(rel, bytes))
}

pub fn start_guest_with_file(
    entry: Option<usize>,
    temporary: bool,
    open_file: Option<(String, Vec<u8>)>,
) -> String {
    start_guest_inner(entry, temporary, copied(open_file), Vec::new(), None)
}

pub fn start_guest_with_file_for_profile(
    entry: Option<usize>,
    temporary: bool,
    open_file: Option<(String, Vec<u8>)>,
    profile_id: Option<String>,
) -> String {
    start_guest_inner(entry, temporary, copied(open_file), Vec::new(), profile_id)
}

pub fn start_guest_with_file_and_mounts(
    entry: Option<usize>,
    temporary: bool,
    open_file: Option<(String, Vec<u8>)>,
    extra_mounts: Vec<cranos_runtime::vfs_bridge::ContainerMount>,
) -> String {
    start_guest_inner(entry, temporary, copied(open_file), extra_mounts, None)
}

/// Starts the package builder with its job. The guest holds `running` until it ends.
pub fn start_builder_guest(
    target: cranos_runtime::linux_app::Entry,
    job: (String, Vec<u8>),
    running: crate::app_installer::BuilderRun,
) -> String {
    start_entry(target, true, copied(Some(job)), None, Some(running))
}

/// Launches a synthesized [`cranos_runtime::linux_app::Entry`] tagged with its resolved
/// `profile_id`, routing into a ready warm shared Zygote host when `share_group` matches.
pub fn start_custom_guest_entry_for_profile(
    target: cranos_runtime::linux_app::Entry,
    temporary: bool,
    open_file: Option<(String, Vec<u8>)>,
    profile_id: Option<String>,
) -> String {
    start_entry(target, temporary, copied(open_file), profile_id, None)
}

const GROUP_HOME_MARKER: &str = "cran-group-home-v1";

async fn has_group_home(target: &cranos_runtime::linux_app::Entry) -> bool {
    let disk = target.disk();
    crate::read_later::read_later(|| {
        crate::ext4::container_image_has_root_file(&disk, GROUP_HOME_MARKER)
    })
    .await
}

fn start_with_shared_home(
    target: cranos_runtime::linux_app::Entry,
    index: Option<usize>,
    handoff: Option<OpenHandoff>,
    profile_id: Option<String>,
    wakes: bool,
) -> Result<String, String> {
    if matches!(handoff, Some(OpenHandoff::CopiedFile(..))) {
        let mut msg = String::with_capacity(64 + target.label.len());
        write_shared_home_copied_err_into(&mut msg, &target.label);
        return Err(msg);
    }
    let mut jobs = guests();
    if let Some((host, running)) = crate::zygote_bridge::find_home_host(&target) {
        if crate::live_window::is_closing(host) {
            return Err("The container closes now. Try again in a few seconds.".into());
        }
        if running && handoff.is_none() {
            let launches = crate::zygote_bridge::launches_of(host, target.program());
            let _ = crate::live_window::show_program(host, &launches);
            let mut msg = String::with_capacity(32);
            write_focused_surface_into(&mut msg, host.surface);
            return Ok(msg);
        }
        let open_file = add_to_running(host, handoff.as_ref()).map_err(|reason| {
            if reason.contains("no active VFS lease") {
                String::from("The container still starts. Open the file again in a few seconds.")
            } else {
                reason
            }
        })?;
        let (_, app_id) = crate::zygote_bridge::enqueue_spawn_entry_on_binding(
            host,
            index,
            &target,
            open_file.as_deref(),
        )?;
        // A program that runs already can open the file in a window behind another program.
        let launches = crate::zygote_bridge::launches_of(host, target.program());
        let _ = crate::live_window::show_program(host, &launches);
        let mut msg = String::with_capacity(48);
        write_app_surface_into(&mut msg, u64::from(app_id), host.surface);
        return Ok(msg);
    }

    let host = target.group_host().ok_or("The container is not shared.")?;
    let slot = if wakes {
        empty_slot(&mut jobs)?
    } else {
        free_slot(&mut jobs)?
    };
    let id = cranos_runtime::lifecycle::allocate_id();
    let mut lease = crate::live_window::Lease::shared_group(id, host.label.clone(), true)?;
    let binding = lease.0;
    crate::clipboard::register_container(binding, host.label.clone(), host.clipboard_policy);
    let group = crate::zygote_bridge::register_group_vm(
        target.share_group.as_deref().unwrap_or_default(),
        target.image(),
        binding,
        cranos_runtime::zygote::ZygoteHostCaps::from_entry(&host),
        true,
        false,
    )?;
    let open_file = match &handoff {
        Some(OpenHandoff::LiveGrant(grant)) => Some(grant.guest_path()),
        Some(OpenHandoff::Link(address)) => Some(address.clone()),
        _ => None,
    };
    let (_, app_id) =
        crate::zygote_bridge::enqueue_first_spawn(binding, index, &target, open_file.as_deref())?;
    if wakes {
        crate::zygote_bridge::wake_with(binding, app_id);
    }
    slot.start(|| {
        (id, async move {
            let mut programs: Option<Vec<(String, Option<cranos_runtime::linux_app::Entry>)>> =
                None;
            let result = async {
                crate::storage_bridge::ensure_service_ready().await?;
                if has_group_home(&target).await {
                    // The command for the application holds the link. The supervisor must not
                    // give it to the next applications.
                    let first = handoff
                        .as_ref()
                        .filter(|h| !matches!(h, OpenHandoff::Link(_)));
                    let result =
                        crate::svm::run_installed_with_handoff(&host, binding, first).await;
                    let catalog = crate::live_window::catalog();
                    if crate::live_window::has_shown(binding, None) {
                        // A program that ended before the guest has its own panel.
                        programs = Some(
                            crate::zygote_bridge::programs_of(&catalog, binding)
                                .into_iter()
                                .map(|(_, name, app)| {
                                    (name, app.and_then(|app| catalog.get(app).cloned()))
                                })
                                .collect(),
                        );
                    }
                    drop(group);
                    return result;
                }
                // An older image runs one application at a time. The lease of the home refuses the
                // next one.
                group.give_to(app_id, &target.label);
                lease.set_application(index, &target, profile_id);
                crate::clipboard::register_container(
                    binding,
                    target.label.clone(),
                    target.clipboard_policy,
                );
                crate::svm::run_installed_with_handoff(&target, binding, handoff.as_ref()).await
            }
            .await;
            if let Err(reason) = result {
                crate::ended_programs::log_error(binding, &target.label, &reason);
                let programs = programs.unwrap_or_else(|| {
                    let label = target.label.clone();
                    alloc::vec![(label, Some(target))]
                });
                lease.ended(programs, &reason);
            }
        })
    })?;
    let mut msg = String::with_capacity(56);
    write_session_queued_into(&mut msg, id, Some(u64::from(app_id)), binding.surface);
    Ok(msg)
}

fn add_to_running(
    host: cranos_runtime::surface::Binding,
    handoff: Option<&OpenHandoff>,
) -> Result<Option<String>, String> {
    match handoff {
        Some(OpenHandoff::LiveGrant(grant)) => crate::vfs_ro::add_live_grant(host, grant).map(Some),
        Some(OpenHandoff::Link(address)) => Ok(Some(address.clone())),
        _ => Ok(None),
    }
}

fn start_entry(
    mut target: cranos_runtime::linux_app::Entry,
    temporary: bool,
    handoff: Option<OpenHandoff>,
    profile_id: Option<String>,
    builder: Option<crate::app_installer::BuilderRun>,
) -> String {
    let session = crate::svm::Session::of(&target, temporary);
    if temporary {
        target.home = None;
        target.home_dir = None;
    }
    if builder.is_none() {
        crate::prepare::note_opened(&target);
    }
    if crate::app_registry::shares_home(&target) {
        return start_with_shared_home(target, None, handoff, profile_id, false).unwrap_or_else(
            |reason| {
                let mut msg = String::with_capacity(8 + reason.len());
                write_error_prefixed_into(&mut msg, &reason);
                msg
            },
        );
    }
    if let Some(ref group) = target.share_group
        && let Some(host_binding) = crate::zygote_bridge::find_ready_group_matching(
            group,
            target.image(),
            &target,
            handoff.is_some(),
        )
        && let Ok((binding, app_id)) =
            crate::zygote_bridge::enqueue_spawn_entry_on_binding(host_binding, None, &target, None)
    {
        let _ = crate::live_window::focus_surface(binding.surface);
        let mut msg = String::with_capacity(56 + group.len());
        write_zygote_queued_into(&mut msg, group, u64::from(app_id), binding.surface);
        return msg;
    }
    let mut jobs = guests();
    let slot = match free_slot(&mut jobs) {
        Ok(slot) => slot,
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            return msg;
        }
    };
    let id = cranos_runtime::lifecycle::allocate_id();
    let lease = match profile_id {
        Some(pid) => crate::live_window::Lease::profile_app(
            id,
            target.label.clone(),
            pid,
            String::from(target.program()),
            target.has_persistent_home(),
        ),
        None => crate::live_window::Lease::shared_group(
            id,
            target.label.clone(),
            target.has_persistent_home(),
        ),
    };
    let mut lease = match lease {
        Ok(lease) => lease,
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            return msg;
        }
    };
    let surface = lease.0.surface;
    if let Some(ref b) = builder {
        b.attach_session(id);
    }
    let result = slot.start(|| {
        (id, async move {
            let mut builder = builder;
            let run = crate::svm::run_installed_with_handoff_mode(
                &target,
                lease.0,
                handoff.as_ref(),
                session,
            );
            if let Err(reason) = run.await {
                crate::ended_programs::log_error(lease.0, &target.label, &reason);
                if builder.is_some() {
                    lease.failed(&cranos_runtime::user_message::app_launch_failure(
                        &target.label,
                        &reason,
                    ));
                } else {
                    let label = target.label.clone();
                    lease.ended(alloc::vec![(label, Some(target))], &reason);
                }
            }
            if let Some(ref mut b) = builder {
                b.mark_exited();
            }
        })
    });
    match result {
        Ok(_) => {
            let mut msg = String::with_capacity(48);
            write_session_queued_into(&mut msg, id, None, surface);
            msg
        }
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            msg
        }
    }
}

/// Older clients pass the image name. The common system has no app disk.
pub fn warm_base_container(_image: &str) -> Result<String, String> {
    if !crate::svm::is_supported() || crate::svm::GUEST_TOOLS.is_empty() || template_size().1 < 2 {
        return Err(String::from(
            "Linux checkpoints require SVM, two guest processors and guest tools",
        ));
    }
    if prepare_linux_base(true) {
        let mut msg = String::with_capacity(24 + cranos_runtime::linux_base::KEY.len());
        msg.push_str("preparing ");
        msg.push_str(cranos_runtime::linux_base::KEY);
        msg.push_str(" in background");
        Ok(msg)
    } else {
        Err(String::from("no room to prepare Linux"))
    }
}

pub(crate) fn template_size() -> (usize, u8) {
    let (_, arena_cap) = crate::mem::model_arena_cap_range();
    let avail_aps = crate::smp::guest_aps();
    // The checkpoint must cover explicit game profiles even when the default app
    // would use fewer processors. Each clone sets its own initial affinity.
    let max = cranos_runtime::mp_table::MAX_VM_VCPUS as u8;
    let sized =
        cranos_runtime::frame_pool::auto_guest_resources(arena_cap, avail_aps, true, 0, max);
    (sized.virtual_ram_mib, sized.vcpus)
}

/// Uses an ordinary cancellable guest slot. A full machine retries once it has room.
pub fn prepare_linux_base(asked: bool) -> bool {
    let (mem_mib, vcpus) = template_size();
    if vcpus < 2 || !crate::svm::is_supported() || crate::svm::GUEST_TOOLS.is_empty() {
        return true;
    }
    if crate::mem::free_guest_ram_bytes() < 1 << 30 {
        return false;
    }
    let mut jobs = guests();
    let Ok(slot) = free_slot(&mut jobs) else {
        return false;
    };
    let Some(preparation) = crate::svm::linux_base::Preparation::begin() else {
        return true;
    };
    let id = cranos_runtime::lifecycle::allocate_id();
    slot.start(|| {
        (id, async move {
            if let Err(reason) = preparation.run(mem_mib, vcpus).await {
                crate::kprintln!("[linux-base] preparation skipped: {reason}");
                if asked {
                    let mut msg = String::with_capacity(36 + reason.len());
                    write_prefixed_str_into(&mut msg, "CranOS could not prepare Linux. ", &reason);
                    crate::cranpose_services_host::show_toast(msg);
                }
            }
        })
    })
    .is_ok()
}

/// Boots a warm Shared Container Host VM for `share_group` (e.g. `desktop`) running `/mnt/cranos_zygote`.
pub fn start_zygote_group_vm(
    group: &str,
    image: &str,
    venus: bool,
    web: bool,
) -> Result<u64, String> {
    if !cranos_runtime::linux_app::valid_share_group(group) {
        return Err(String::from("invalid zygote share group name"));
    }
    if let Some(existing) = crate::zygote_bridge::find_ready_group(group, image) {
        return Ok(existing.surface);
    }
    let mut jobs = guests();
    let slot = free_slot(&mut jobs)?;
    let id = cranos_runtime::lifecycle::allocate_id();
    let mut shared_title = String::with_capacity(8 + group.len());
    write_prefixed_str_into(&mut shared_title, "Shared: ", group);
    let mut lease =
        crate::live_window::Lease::shared_group(id, shared_title, false).map_err(String::from)?;
    let surface = lease.0.surface;
    let group_s = String::from(group);
    let image_s = String::from(image);
    slot.start(|| {
        (id, async move {
            if let Err(err) =
                crate::svm::run_zygote_group_vm(&group_s, &image_s, venus, web, lease.0).await
            {
                crate::kprintln!("[zygote] group '{group_s}' failed: {err}");
                lease.ended(alloc::vec![(group_s, None)], &err);
            }
        })
    })
    .map_err(String::from)?;
    Ok(surface)
}

/// Starts a program that no person asked for. Returns its instance and its surface.
pub fn prepare_guest(
    index: usize,
    target: cranos_runtime::linux_app::Entry,
    session: crate::svm::Session,
) -> Result<(u64, u64), String> {
    let host = target
        .group_host()
        .filter(|_| crate::app_registry::shares_home(&target));
    let mut jobs = guests();
    let slot = free_slot(&mut jobs)?;
    let id = cranos_runtime::lifecycle::allocate_id();
    let title = host.as_ref().map(|host| host.label.clone());
    let mut lease =
        crate::live_window::Lease::hidden(id, index, target.has_persistent_home(), title)?;
    let (binding, surface) = (lease.0, lease.0.surface);
    let group = match &host {
        Some(host) => {
            let group = crate::zygote_bridge::register_group_vm(
                host.share_group.as_deref().unwrap_or_default(),
                host.image(),
                binding,
                cranos_runtime::zygote::ZygoteHostCaps::from_entry(host),
                true,
                true,
            )?;
            crate::zygote_bridge::enqueue_spawn_entry_on_binding(
                binding,
                Some(index),
                &target,
                None,
            )?;
            Some(group)
        }
        None => None,
    };
    slot.start(|| {
        (id, async move {
            let _group = group;
            let result = async {
                if host.is_some() && !has_group_home(&target).await {
                    return Err("The container image is too old for two applications.".into());
                }
                crate::svm::run_installed_with_handoff_mode(
                    host.as_ref().unwrap_or(&target),
                    binding,
                    None,
                    session,
                )
                .await
            };
            if let Err(reason) = result.await {
                crate::ended_programs::log_error(binding, &target.label, &reason);
                if !crate::live_window::is_hidden(surface) {
                    let label = target.label.clone();
                    lease.ended(alloc::vec![(label, Some(target))], &reason);
                }
            }
        })
    })?;
    Ok((id, surface))
}

fn start_guest_inner(
    entry: Option<usize>,
    temporary: bool,
    handoff: Option<OpenHandoff>,
    extra_mounts: Vec<cranos_runtime::vfs_bridge::ContainerMount>,
    profile_id: Option<String>,
) -> String {
    start_guest_as(entry, temporary, handoff, extra_mounts, profile_id, false)
}

fn start_guest_as(
    entry: Option<usize>,
    temporary: bool,
    handoff: Option<OpenHandoff>,
    extra_mounts: Vec<cranos_runtime::vfs_bridge::ContainerMount>,
    profile_id: Option<String>,
    wakes: bool,
) -> String {
    let Some(index) = entry else {
        return submit_build(r#"{"action":"window","inputs":""}"#).result_text;
    };
    let Some(mut target) = crate::live_window::catalog().get(index).cloned() else {
        return "error: unknown Linux application".into();
    };
    let session = crate::svm::Session::of(&target, temporary);
    if temporary {
        target.home = None;
        target.home_dir = None;
    }
    let catalog_target = extra_mounts.is_empty();
    for mount in extra_mounts {
        let already_mounted = target
            .mounts
            .iter()
            .any(|m| m.host_path.trim_end_matches('/') == mount.host_path.trim_end_matches('/'));
        if !already_mounted
            && target.mounts.len() < cranos_runtime::vfs_bridge::MAX_CONTAINER_MOUNTS
            && !target.mounts.iter().any(|m| m.alias == mount.alias)
        {
            target.mounts.push(mount);
        }
    }
    if session == crate::svm::Session::Saved
        && handoff.is_none()
        && profile_id.is_none()
        && catalog_target
        && let Some(surface) = crate::prepare::click(index, &target)
    {
        let mut msg = String::with_capacity(24);
        write_surface_id_only_into(&mut msg, surface);
        return msg;
    }
    if !wakes {
        crate::prepare::note_opened(&target);
    }
    if crate::app_registry::shares_home(&target) {
        return start_with_shared_home(target, Some(index), handoff, profile_id, wakes)
            .unwrap_or_else(|reason| {
                let mut msg = String::with_capacity(8 + reason.len());
                write_error_prefixed_into(&mut msg, &reason);
                msg
            });
    }
    if let Some(ref group) = target.share_group
        && let Some(host_binding) = crate::zygote_bridge::find_ready_group_matching(
            group,
            target.image(),
            &target,
            matches!(handoff, Some(OpenHandoff::CopiedFile(..))),
        )
    {
        match add_to_running(host_binding, handoff.as_ref()) {
            Ok(grant_path) => {
                if let Ok((binding, app_id)) = crate::zygote_bridge::enqueue_spawn_entry_on_binding(
                    host_binding,
                    Some(index),
                    &target,
                    grant_path.as_deref(),
                ) {
                    let launches = crate::zygote_bridge::launches_of(binding, target.program());
                    let _ = crate::live_window::show_program(binding, &launches);
                    let mut msg = String::with_capacity(56 + group.len());
                    write_zygote_queued_into(&mut msg, group, u64::from(app_id), binding.surface);
                    return msg;
                }
            }
            Err(reason) => {
                // Fail closed on policy/path denial (never enqueue an empty spawn without the
                // requested document); only fall back to cold launch when the warm host exited
                // mid-flight and no longer holds a VFS lease.
                if !reason.contains("no active VFS lease") {
                    let mut msg = String::with_capacity(8 + reason.len());
                    write_error_prefixed_into(&mut msg, &reason);
                    return msg;
                }
            }
        }
    }
    let mut jobs = guests();
    let slot = if wakes {
        empty_slot(&mut jobs)
    } else {
        free_slot(&mut jobs)
    };
    let slot = match slot {
        Ok(slot) => slot,
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            return msg;
        }
    };
    let id = cranos_runtime::lifecycle::allocate_id();
    let mut lease = match crate::live_window::Lease::application_for_profile(
        id,
        index,
        target.has_persistent_home(),
        profile_id,
    ) {
        Ok(lease) => lease,
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            return msg;
        }
    };
    let surface = lease.0.surface;
    let result = slot.start(|| {
        (id, async move {
            let run = crate::svm::run_installed_with_handoff_mode(
                &target,
                lease.0,
                handoff.as_ref(),
                session,
            );
            if let Err(reason) = run.await {
                crate::ended_programs::log_error(lease.0, &target.label, &reason);
                let label = target.label.clone();
                lease.ended(alloc::vec![(label, Some(target))], &reason);
            }
        })
    });
    match result {
        Ok(_) => {
            let mut msg = String::with_capacity(48);
            write_session_queued_into(&mut msg, id, None, surface);
            msg
        }
        Err(reason) => {
            let mut msg = String::with_capacity(8 + reason.len());
            write_error_prefixed_into(&mut msg, reason);
            msg
        }
    }
}

pub(super) fn exec_run_linux_vm(resolved: String, json_payload: &str) -> ToolOutcome {
    let preset = extract_json_str_cow(json_payload, "preset").unwrap_or(Cow::Borrowed("wayland"));
    let gpu_pt = extract_json_bool(json_payload, "gpu_passthrough").unwrap_or(false);
    if gpu_pt && crate::nvgpu_llm::is_active() {
        return ToolOutcome::plain(
            resolved,
            String::from("[tool run_linux_vm -> blocked (LLM active on GPU)]"),
            String::from(
                "Cannot pass the RTX GPU through while a model is loaded in VRAM. Call with gpu_passthrough=false or unload the model first.",
            ),
        );
    }
    let (def_initrd, def_blk, def_mem, def_exits, def_cmd) = match preset.as_ref() {
        "builder" => (
            Some("/EFI/cranos/CRANOSBL.CPO"),
            Some("vol0:/cranos/slotb_builder.img"),
            768usize,
            4_000_000u32,
            Some("console=ttyS0 earlycon=uart,io,0x3f8 quiet panic=-1 printk.devkmsg=on"),
        ),
        "custom" => (None, None, 256usize, 200_000u32, None),
        _ => (
            Some("/EFI/cranos/CRANOSWL.CPO"),
            None,
            256usize,
            200_000u32,
            Some("console=ttyS0 quiet panic=-1"),
        ),
    };
    let kernel = extract_json_str_cow(json_payload, "kernel")
        .unwrap_or(Cow::Borrowed(crate::build_service::DEFAULT_LINUX_KERNEL));
    let initrd = extract_json_str_cow(json_payload, "initrd").or(def_initrd.map(Cow::Borrowed));
    let blk = extract_json_str_cow(json_payload, "blk").or(def_blk.map(Cow::Borrowed));
    let cmdline = extract_json_str_cow(json_payload, "cmdline").or(def_cmd.map(Cow::Borrowed));
    let mem_mib = extract_json_usize(json_payload, "mem_mib")
        .unwrap_or(def_mem)
        .clamp(64, 2048);
    let max_exits = (extract_json_usize(json_payload, "max_exits").unwrap_or(def_exits as usize)
        as u32)
        .clamp(1_000, 4_000_000);
    match crate::svm::boot_linux_bzimage_from_ext4(
        &kernel,
        initrd.as_deref(),
        blk.as_deref(),
        mem_mib,
        max_exits,
        cmdline.as_deref(),
        if gpu_pt {
            crate::svm::TestCard::Given
        } else {
            crate::svm::TestCard::None
        },
        None,
    ) {
        Ok(mut json_res) => {
            truncate_chars_in_place(&mut json_res, 1800);
            outcome_arg_ok(resolved, "run_linux_vm", &preset, json_res)
        }
        Err(err) => outcome_arg_status_err(resolved, "run_linux_vm", &preset, &err),
    }
}
