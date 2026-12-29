use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_app_surface_into, write_focused_surface_into, write_session_queued_into,
    write_shared_home_copied_err_into,
};

use crate::svm::OpenHandoff;

use super::super::guest_slots::{empty_slot, free_slot, guests};

const GROUP_HOME_MARKER: &str = "cran-group-home-v1";

pub(super) fn copied(open_file: Option<(String, Vec<u8>)>) -> Option<OpenHandoff> {
    open_file.map(|(rel, bytes)| OpenHandoff::CopiedFile(rel, bytes))
}

pub(super) async fn has_group_home(target: &cranos_runtime::linux_app::Entry) -> bool {
    let disk = target.disk();
    crate::read_later::read_later(|| {
        crate::ext4::container_image_has_root_file(&disk, GROUP_HOME_MARKER)
    })
    .await
}

pub(super) fn add_to_running(
    host: cranos_runtime::surface::Binding,
    handoff: Option<&OpenHandoff>,
) -> Result<Option<String>, String> {
    match handoff {
        Some(OpenHandoff::LiveGrant(grant)) => crate::vfs_ro::add_live_grant(host, grant).map(Some),
        Some(OpenHandoff::Link(address)) => Ok(Some(address.clone())),
        _ => Ok(None),
    }
}

pub(super) fn start_with_shared_home(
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
