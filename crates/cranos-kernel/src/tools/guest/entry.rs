use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::kernel_tools_cranscript_snaphost_hotpath::{
    write_session_queued_into, write_zygote_queued_into,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::write_error_prefixed_into;

use crate::svm::OpenHandoff;

use super::super::guest_slots::{free_slot, guests};
use super::shared_home::{copied, start_with_shared_home};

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
