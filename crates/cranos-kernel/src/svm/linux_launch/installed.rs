use alloc::string::String;

use crate::read_later::read_later;
use cranos_runtime::guest_kernel;
use cranos_runtime::guest_room;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{format_mib_limit_err, with_app_snap_key};

use super::super::services::{GRAPHICS_KERNEL_PATH, GUEST_TOOLS};
use super::installed_cold::{ColdLaunchArgs, launch_installed_cold};
use super::installed_leases::{
    InstalledLeases, OpenHandoff, Session, clean_files, prepare_direct_gpu_hw,
};
use super::installed_restore::{RestoreLaunchArgs, RestoreOutcome, try_restore_installed_snapshot};

pub async fn run_installed_with_handoff(
    target: &cranos_runtime::linux_app::Entry,
    id: cranos_runtime::surface::Binding,
    handoff: Option<&OpenHandoff>,
) -> Result<(), String> {
    run_installed_with_handoff_mode(target, id, handoff, Session::Saved).await
}

pub async fn run_installed_with_handoff_mode(
    target: &cranos_runtime::linux_app::Entry,
    id: cranos_runtime::surface::Binding,
    handoff: Option<&OpenHandoff>,
    session: Session,
) -> Result<(), String> {
    let ephemeral = session != Session::Saved;
    let asked_ns = crate::cpu::now_nanos();
    if !crate::smp::lapic_timer_ready() {
        return Err("Linux applications need the host preemption timer".into());
    }
    crate::vm_snapshot_store::opened().await;
    if !crate::boot_trace::snapshot_store_recorded() && crate::vm_snapshot_store::is_open() {
        crate::boot_trace::record_snapshot_store_ready();
    }
    let app_key = match session {
        Session::Temporary | Session::NextTemporary => crate::session_end::temporary_name(target),
        Session::Saved | Session::Clean => crate::session_end::memory_name(target),
    };
    let hidden = crate::live_window::is_hidden(id.surface);
    let in_ram = || {
        crate::vm_snapshot_host::get_snapshot(&cranos_runtime::vm_snapshot::cache_name(&app_key))
            .is_some()
    };
    if !ephemeral && target.keep_memory && !in_ram() {
        let key = crate::vm_snapshot_store::key_comes(&app_key).await;
        key.inspect_err(|why| crate::old_memory::start_waits(target, &app_key, why))?;
    }
    // The guest continues with its own copy or with a clone of the common system. A copy on the disk
    // needs its place in the memory first.
    let one_start =
        (session == Session::Temporary && target.keep_memory && target.mounts.is_empty())
            .then(|| crate::prepare::OneStart::claim(&app_key))
            .flatten();
    let goes_on = match session {
        Session::Saved => target.keep_memory && crate::vm_snapshot_host::has_copy(&app_key),
        // Without the key of its copy this start is a new one.
        Session::Temporary => {
            one_start.is_some()
                && crate::vm_snapshot_host::is_prepared(&app_key)
                && (in_ram() || crate::vm_snapshot_store::key_comes(&app_key).await.is_ok())
        }
        Session::NextTemporary | Session::Clean => false,
    };
    let copy = if goes_on {
        app_key.as_str()
    } else {
        cranos_runtime::linux_base::KEY
    };
    let start = guest_room::LINUX_START + crate::vm_snapshot_host::bytes_on_disk(copy);
    let need = guest_room::Need {
        start,
        ..guest_room::Need::LINUX
    };
    // A refusal comes here, before this start changes anything.
    let room = crate::guest_room::claim(id.instance, need, &[copy], !hidden).await?;
    let leases = InstalledLeases::open(target, id, handoff, &app_key, hidden).await?;
    let mut direct_gpu_lease = if target.render == Some(cranos_runtime::render::Backend::DirectGpu)
    {
        crate::gpu_bridge::leave_direct_gpu().await;
        Some(crate::gpu_bridge::acquire_direct_gpu(id)?)
    } else {
        None
    };
    let mut direct_gpu_hw = if direct_gpu_lease.is_some() {
        Some(prepare_direct_gpu_hw().await?)
    } else {
        None
    };
    let (mut opened_blk_ro, snapshot_image) = if direct_gpu_hw.is_none() {
        read_later(|| {
            let mut file = crate::svm_mmio::GuestDiskFile::open(&target.disk()).ok();
            let image = file.as_mut().and_then(|file| file.snapshot_image());
            (file, image)
        })
        .await
    } else {
        (None, None)
    };
    let wants_card = target.render == Some(cranos_runtime::render::Backend::Venus);
    let clean = snapshot_image
        .map(|image| clean_files(target, id, image))
        .unwrap_or_default();
    let (container, clean) = match session {
        Session::Clean => (clean.first().map(String::as_str), &[][..]),
        Session::Saved if target.keep_memory => (Some(app_key.as_str()), &clean[..]),
        _ => (None, &clean[..]),
    };
    let new_card = || {
        crate::gpu_bridge::acquire_venus_client(
            id,
            container,
            clean,
            1280,
            720,
            target.nvenc,
            target.vrbus,
        )
    };
    // The program can have its own card from the last time. A Temporary start leaves it to the saved one.
    let copy_has_card = match session {
        Session::Saved => true,
        _ => goes_on,
    } && crate::gpu_bridge::parking::waits_for(&app_key);
    let mut venus_lease = if wants_card && !copy_has_card {
        Some(new_card().await?)
    } else {
        None
    };
    let is_gpu_heavy = wants_card || direct_gpu_lease.is_some();
    let (_, arena_cap) = crate::mem::model_arena_cap_range();
    let avail_aps = crate::smp::guest_aps();
    let desired_vcpus = if target.vcpus == 0 && target.vrbus {
        // VR game containers (Wine + DXVK + OpenXR + NVENC) benefit directly from full SMP
        // concurrency (clamped to MAX_VM_VCPUS = 8 by auto_guest_resources).
        cranos_runtime::mp_table::MAX_VM_VCPUS as u8
    } else {
        target.vcpus as u8
    };
    let sized = cranos_runtime::frame_pool::auto_guest_resources(
        arena_cap,
        avail_aps,
        is_gpu_heavy,
        target.memory_mib,
        desired_vcpus,
    );
    let guest_kernel = if direct_gpu_hw.is_none() {
        guest_kernel::OWN
    } else {
        GRAPHICS_KERNEL_PATH
    };
    let prior = (sized.virtual_ram_mib, sized.vcpus);
    let layout = crate::tools::template_size();
    // Every new clone has the CPU topology and physical address map of the same system.
    let common = guest_kernel == guest_kernel::OWN && !GUEST_TOOLS.is_empty() && layout.1 >= 2;
    let (guest_mem_mib, requested_vcpus) = if common { layout } else { prior };
    let clone_mem = common.then(|| {
        cranos_runtime::linux_base::resolve_clone_memory_limit(target.memory_mib, guest_mem_mib)
    });
    let open_path_arg = match (&leases.initial_grant_path, &handoff) {
        (Some(p), _) => Some(p.as_str()),
        (None, Some(OpenHandoff::CopiedFile(rel, _))) => Some(rel.as_str()),
        (None, Some(OpenHandoff::Link(address))) => Some(address.as_str()),
        _ => None,
    };
    let disk_mib = if let Some(OpenHandoff::CopiedFile(_, bytes)) = handoff {
        if bytes.len() > cranos_runtime::intent::MAX_INTENT_FILE_BYTES {
            return Err(format_mib_limit_err(
                "open file exceeds ",
                cranos_runtime::intent::MAX_INTENT_FILE_BYTES >> 20,
                " MiB container handoff limit",
            ));
        }
        (bytes.len() >> 20).saturating_add(4).clamp(8, 72)
    } else {
        8
    };
    // An ephemeral Temporary session of a persistent-home app must never delete or overwrite
    // the Saved session's kept memory on Quit or close.
    let _kept_memory =
        (!ephemeral).then(|| crate::session_end::KeptMemory::new(id.surface, &app_key));
    #[cfg(feature = "wgpu-custom")]
    let _shader_surface_guard = crate::wgpu_custom::SurfaceShaderGuard(id.surface);
    // The proof that nobody changed the home since the copy of the memory. 0 never proves it.
    let home_proof = if let Some(home_id) = target.home {
        Some(
            crate::guest_volume::ready(home_id)
                .await?
                .read_fingerprint()
                .await
                .unwrap_or(0),
        )
    } else {
        leases.home_number
    };
    let is_zygote = target.program() == "zygote";
    let is_group = is_zygote && crate::zygote_bridge::has_own_programs(id);
    let saves = !is_zygote || is_group;
    // Mount grants can change between launches. A Temporary start of a program with a saved home never
    // replaces the saved state and leaves no copy. The memory of a program with the switch off never
    // becomes a copy. A copy of one processor has no table of the programs of a group.
    let allow_app_snap = matches!(session, Session::Saved | Session::NextTemporary)
        && target.mounts.is_empty()
        && target.keep_memory
        && (!is_zygote || is_group && requested_vcpus >= 2);
    crate::vm_snapshot_host::make_room(&[copy], room.room).await;
    // A kept program continues with the size that it has, unless its guest gets another chosen size.
    let kept = |(mem_mib, vcpus), is_common| {
        (
            cranos_runtime::vm_snapshot::kept_size(target.memory_mib, mem_mib, is_common),
            vcpus,
        )
    };
    let (size, before) = (
        kept((guest_mem_mib, requested_vcpus), common),
        kept(prior, false),
    );
    let continues = match session {
        Session::Saved => allow_app_snap,
        _ => goes_on,
    };
    let app_snap_candidate = if continues && let Some(image) = snapshot_image {
        crate::vm_snapshot_host::load_or_get_app_snapshot_checked(
            &app_key,
            image,
            home_proof,
            size.0,
            size.1,
            (before != size).then_some(before),
        )
        .await
        .filter(|snap| {
            snap.manifest.platform.as_ref().is_some_and(|p| {
                // The supervisor of a group gets the file with its program.
                p.group.is_some() == is_group
                    && (is_group
                        || p.cookie_gpa == 0
                        || cranos_runtime::vm_snapshot::can_restore_app_cookie(
                            snap.cookie_version(),
                            open_path_arg.unwrap_or(""),
                        ))
            })
        })
    } else {
        None
    };
    // From here on this start uses up the copy of the program, so a refusal comes before.
    crate::vm_snapshot_host::has_room_for_linux(guest_mem_mib)?;
    // The card exists one time, so no other start can use this copy.
    let token = app_snap_candidate
        .as_ref()
        .and_then(|s| s.manifest.card(crate::svm_mmio::RENDER_BASE));
    let nobody_used_it = app_snap_candidate
        .as_ref()
        .is_some_and(|s| s.is_prepared_with_card());
    let kept_card = token.map(|token| {
        with_app_snap_key(&app_key, |k| {
            let _ = crate::vm_snapshot_host::delete_snapshot(k);
        });
        if wants_card {
            crate::gpu_bridge::parking::take(id, &token)
        } else {
            Err(String::from(
                "this program does not use the graphics card any more",
            ))
        }
    });
    // The program changes its home without a trace in the proof. After a loss of power the same
    // copy must not continue again. The mark does this work for a home folder. Two Temporary starts
    // never share a copy, because it can hold random numbers and the names of a session.
    // A copy that does not fit this start leaves too, and CranOS makes a new one.
    let one_start = one_start.filter(|_| goes_on);
    let stays = (one_start.is_some() || app_snap_candidate.is_some() && target.home.is_some())
        && !crate::vm_snapshot_store::forget(&app_key).await;
    if let Some(one_start) = &one_start {
        with_app_snap_key(&app_key, |k| {
            let _ = crate::vm_snapshot_host::delete_snapshot(k);
        });
        one_start.uses_copy(app_snap_candidate.is_some());
    }
    let mut app_snap_candidate = app_snap_candidate.filter(|_| !stays);
    let kept_card = if stays {
        kept_card.map(|_| Err(String::from("the disk did not remove the old copy")))
    } else {
        kept_card
    };
    if let Some(card) = kept_card {
        let _ = crate::vm_snapshot_store::forget(&app_key).await;
        let lease = match card {
            Ok(card) => card.attach().await,
            Err(why) => Err(why),
        };
        match lease {
            Ok(lease) => venus_lease = Some(lease),
            Err(why) => {
                crate::kprintln!("[kept-card] '{app_key}' starts new: {why}");
                if !nobody_used_it {
                    crate::vm_snapshot_host::tell_lost_card(&app_key);
                }
                if crate::session_end::is_active() {
                    return Err(why);
                }
                app_snap_candidate = None;
            }
        }
    }
    if wants_card && venus_lease.is_none() {
        // Another Temporary start can own the prepared copy and its card.
        if session == Session::Saved || one_start.is_some() {
            crate::gpu_bridge::parking::end(&app_key);
        }
        venus_lease = Some(new_card().await?);
    }
    drop(one_start);
    // This start deletes the saved copy.
    if let (Some(folder), Some(number)) = (&leases.home_folder, leases.home_number) {
        crate::home_mark::forget(number, folder);
    }
    if let (Some(snap), Some(image)) = (app_snap_candidate, snapshot_image) {
        match try_restore_installed_snapshot(RestoreLaunchArgs {
            target,
            id,
            handoff,
            open_path_arg,
            session,
            ephemeral,
            asked_ns,
            app_key: &app_key,
            snap,
            image,
            allow_app_snap,
            is_zygote,
            is_group,
            saves,
            common,
            is_gpu_heavy,
            opened_blk_ro: &mut opened_blk_ro,
            venus_lease: &mut venus_lease,
            direct_gpu_lease: &mut direct_gpu_lease,
        })
        .await
        {
            RestoreOutcome::Finished(res) => return res,
            RestoreOutcome::RetryCold => {
                if wants_card {
                    venus_lease = Some(new_card().await?);
                }
            }
            RestoreOutcome::NotRestored => {}
        }
    }
    if venus_lease
        .as_ref()
        .is_some_and(|lease| lease.guest_info().kept)
    {
        // No place was free for the copy, so the program starts new with a new card.
        drop(venus_lease.take());
        venus_lease = Some(new_card().await?);
    }
    launch_installed_cold(ColdLaunchArgs {
        target,
        id,
        handoff,
        open_path_arg,
        ephemeral,
        app_key,
        allow_app_snap,
        is_zygote,
        is_group,
        saves,
        common,
        is_gpu_heavy,
        guest_kernel,
        guest_mem_mib,
        disk_mib,
        requested_vcpus,
        prior_vcpus: prior.1,
        clone_mem,
        snapshot_image,
        opened_blk_ro: opened_blk_ro.take(),
        venus_lease,
        direct_gpu_hw: direct_gpu_hw.take(),
        direct_gpu_lease: direct_gpu_lease.take(),
    })
    .await
}
