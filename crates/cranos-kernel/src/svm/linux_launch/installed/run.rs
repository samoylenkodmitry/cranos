use alloc::string::String;

use super::super::installed_cold::{ColdLaunchArgs, launch_installed_cold};
use super::super::installed_leases::{OpenHandoff, Session, prepare_direct_gpu_hw};
use super::super::installed_restore::{
    RestoreLaunchArgs, RestoreOutcome, try_restore_installed_snapshot,
};
use super::prepare::{CardSpec, SessionPrep, prepare_session_and_room};
use super::resources::{compute_guest_sizing, resolve_open_path_arg};
use super::snapshot::{SnapshotResolveArgs, resolve_snapshot_and_card};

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
    let SessionPrep {
        room,
        mut leases,
        one_start,
        asked_ns,
        ephemeral,
        app_key,
        goes_on,
    } = prepare_session_and_room(target, id, handoff, session).await?;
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
        (leases.opened_blk_ro.take(), leases.snapshot_image)
    } else {
        let _ = leases.opened_blk_ro.take();
        (None, None)
    };
    let wants_card = target.render == Some(cranos_runtime::render::Backend::Venus);
    let card_spec = CardSpec::new(target, id, session, snapshot_image);
    // The program can have its own card from the last time. A Temporary start leaves it to the saved one.
    let copy_has_card = match session {
        Session::Saved => true,
        _ => goes_on,
    } && crate::gpu_bridge::parking::waits_for(&app_key);
    let mut venus_lease = if wants_card && !copy_has_card {
        Some(card_spec.acquire(&app_key).await?)
    } else {
        None
    };
    let sizing = compute_guest_sizing(
        target,
        id,
        handoff,
        session,
        wants_card || direct_gpu_lease.is_some(),
        direct_gpu_hw.is_none(),
    )?;
    let open_path_arg = resolve_open_path_arg(&leases.initial_grant_path, &handoff);
    // An ephemeral Temporary session of a persistent-home app must never delete or overwrite
    // the Saved session's kept memory on Quit or close.
    let _kept_memory =
        (!ephemeral).then(|| crate::session_end::KeptMemory::new(id.surface, &app_key));
    #[cfg(feature = "wgpu-custom")]
    let _shader_surface_guard = crate::wgpu_custom::SurfaceShaderGuard(id.surface);

    let app_snap_candidate = resolve_snapshot_and_card(SnapshotResolveArgs {
        target,
        id,
        session,
        app_key: &app_key,
        goes_on,
        room_bytes: room.room,
        one_start,
        home_folder: leases.home_folder.as_ref(),
        home_number: leases.home_number,
        snapshot_image,
        open_path_arg,
        sizing: &sizing,
        wants_card,
        card_spec: &card_spec,
        venus_lease: &mut venus_lease,
    })
    .await?;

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
            allow_app_snap: sizing.allow_app_snap,
            is_zygote: sizing.is_zygote,
            is_group: sizing.is_group,
            saves: sizing.saves,
            common: sizing.common,
            is_gpu_heavy: sizing.is_gpu_heavy,
            opened_blk_ro: &mut opened_blk_ro,
            venus_lease: &mut venus_lease,
            direct_gpu_lease: &mut direct_gpu_lease,
        })
        .await
        {
            RestoreOutcome::Finished(res) => return res,
            RestoreOutcome::RetryCold => {
                if wants_card {
                    venus_lease = Some(card_spec.acquire(&app_key).await?);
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
        venus_lease = Some(card_spec.acquire(&app_key).await?);
    }
    launch_installed_cold(ColdLaunchArgs {
        target,
        id,
        handoff,
        open_path_arg,
        ephemeral,
        app_key,
        allow_app_snap: sizing.allow_app_snap,
        is_zygote: sizing.is_zygote,
        is_group: sizing.is_group,
        saves: sizing.saves,
        common: sizing.common,
        is_gpu_heavy: sizing.is_gpu_heavy,
        guest_kernel: sizing.guest_kernel,
        guest_mem_mib: sizing.guest_mem_mib,
        disk_mib: sizing.disk_mib,
        requested_vcpus: sizing.requested_vcpus,
        prior_vcpus: sizing.prior.1,
        clone_mem: sizing.clone_mem,
        snapshot_image,
        opened_blk_ro: opened_blk_ro.take(),
        venus_lease,
        direct_gpu_hw: direct_gpu_hw.take(),
        direct_gpu_lease: direct_gpu_lease.take(),
    })
    .await
}
