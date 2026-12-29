use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use cranos_runtime::guest::Window;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::with_app_snap_key;
use cranos_runtime::sparse_ram_disk::SparseRamDisk;

use super::super::guest_run::{RunGuestExtras, run_guest_sliced_ex};
use super::super::services::workspace_files;
use super::super::vm_exec::GuestLaunch;
use super::installed_leases::{OpenHandoff, Session};
use super::workspace::application_result;

pub(super) enum RestoreOutcome {
    Finished(Result<(), String>),
    RetryCold,
    NotRestored,
}

pub(super) struct RestoreLaunchArgs<'a, L> {
    pub(super) target: &'a cranos_runtime::linux_app::Entry,
    pub(super) id: cranos_runtime::surface::Binding,
    pub(super) handoff: Option<&'a OpenHandoff>,
    pub(super) open_path_arg: Option<&'a str>,
    pub(super) session: Session,
    pub(super) ephemeral: bool,
    pub(super) asked_ns: u64,
    pub(super) app_key: &'a str,
    pub(super) snap: Arc<crate::vm_snapshot_host::LiveVmSnapshot>,
    pub(super) image: cranos_runtime::vm_snapshot::SnapshotImage,
    pub(super) allow_app_snap: bool,
    pub(super) is_zygote: bool,
    pub(super) is_group: bool,
    pub(super) saves: bool,
    pub(super) common: bool,
    pub(super) is_gpu_heavy: bool,
    pub(super) opened_blk_ro: &'a mut Option<crate::svm_mmio::GuestDiskFile>,
    pub(super) venus_lease: &'a mut Option<crate::gpu_bridge::VenusClientLease>,
    pub(super) direct_gpu_lease: &'a mut Option<L>,
}

pub(super) async fn try_restore_installed_snapshot<L>(
    args: RestoreLaunchArgs<'_, L>,
) -> RestoreOutcome {
    let RestoreLaunchArgs {
        target,
        id,
        handoff,
        open_path_arg,
        session,
        ephemeral,
        asked_ns,
        app_key,
        snap,
        image,
        allow_app_snap,
        is_zygote,
        is_group,
        saves,
        common,
        is_gpu_heavy,
        opened_blk_ro,
        venus_lease,
        direct_gpu_lease,
    } = args;

    let snap_key = snap.name.clone();
    let snap_vcpus = snap.manifest.vcpus.len();
    if !ephemeral && (target.has_persistent_home() || (!allow_app_snap && !is_zygote)) {
        with_app_snap_key(app_key, |k| {
            let _ = crate::vm_snapshot_host::delete_snapshot(k);
        });
        let _ = crate::vm_snapshot_store::forget(app_key).await;
    }
    let (blk_ro, smp_vcpus) = if snap_vcpus >= 2
        && let Some(slot_idx) = crate::svm_smp::try_acquire_smp_app_slot()
    {
        let reservation = crate::svm_smp::SmpVcpuReservation::new_pooled(slot_idx, snap_vcpus);
        let taken = opened_blk_ro.take();
        let blk = match taken.as_ref() {
            Some(f) => f.proxy(&crate::svm_smp::SMP_APP_BLK_CHANNELS[slot_idx], false),
            None => crate::svm_mmio::BlkBacking::Slice(&[]),
        };
        (blk, Some((reservation, taken)))
    } else {
        let blk = match opened_blk_ro.take() {
            Some(f) => crate::svm_mmio::BlkBacking::File(f),
            None => crate::svm_mmio::BlkBacking::Slice(&[]),
        };
        (blk, None)
    };
    if snap_vcpus != 1 && smp_vcpus.is_none() {
        return RestoreOutcome::NotRestored;
    }

    let mut ws_disk = SparseRamDisk::new(8 << 20);
    let restore_gen = snap.clones_spawned.load(Ordering::Relaxed) + 1;
    let group = snap
        .manifest
        .platform
        .as_ref()
        .and_then(|p| p.group.as_ref());
    let before = group.and_then(|group| {
        crate::zygote_bridge::continue_from(id, group, snap.prepared.load(Ordering::Acquire))
    });
    if let Some((handoff, path)) = handoff.zip(open_path_arg).filter(|_| !is_group) {
        crate::live_window::expect_kept_open(id, handoff, path);
    }
    // Wait until the calibrated TSC rate is known right before resuming guest clocks.
    crate::cpu::final_rate().await;
    let mut cookie = crate::vm_snapshot_host::make_fresh_cookie(restore_gen, "", "");
    if common {
        let limit = cranos_runtime::linux_base::resolve_clone_memory_limit(
            target.memory_mib,
            snap.manifest.mem_mib as usize,
        );
        cranos_runtime::linux_base::write_memory_limit_flag_into(limit, &mut cookie.launch_flags);
    }
    let t_restore0 = crate::cpu::now_nanos();
    let res = unsafe {
        run_guest_sliced_ex(
            GuestLaunch {
                mem_mib: snap.manifest.mem_mib as usize,
                load_gpa: 0x0100_0000,
                entry_gpa: 0x0100_0200,
                initial_rdi: 0,
                initial_rsi: 0,
                initial_rsp: 0,
                linux_gdt: true,
                image: &[],
                input_events: &[],
                blk_ro,
                blk_rw: crate::svm_mmio::BlkBacking::RamRw(&mut ws_disk),
                console_rx: &[],
                max_exits: if is_gpu_heavy { 20_000_000 } else { 6_000_000 },
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus,
                venus_lease: venus_lease.take(),
                local_venus: None,
            },
            |_| {},
            |_| {},
            true,
            Some(Window::Application(id, target.render, target.home)),
            RunGuestExtras {
                asked_ns,
                demand_premap: None,
                storage_service: None,
                snapshot_capture: None,
                smp_snapshot_capture: saves.then(|| crate::svm_smp::SmpSnapshotCaptureCfg {
                    app_key: String::from(app_key),
                    image,
                    copies: allow_app_snap,
                }),
                snapshot_restore: Some((snap, cookie)),
                ..Default::default()
            },
        )
        .await
    };
    let total_ms = crate::cpu::now_nanos().saturating_sub(t_restore0) / 1_000_000;
    if session == Session::Temporary
        && !crate::live_window::has_shown(id, None)
        && !crate::ended_programs::is_wanted(id, None)
    {
        crate::prepare::refuse_copies(app_key, image.version());
    }
    let mut retry_clean_from_cold = false;
    if let Ok(ref r) = res {
        let serial_all = String::from_utf8_lossy(&r.serial_out);
        let poisoned_gpu = serial_all.contains("---[ end trace")
            || serial_all.contains("minor_leak=1")
            || serial_all.contains("drm_minor_busy=1")
            || serial_all.contains("drm_fd_busy=1")
            || serial_all.contains("on minor 1")
            || serial_all.contains("on minor 2");
        if poisoned_gpu {
            with_app_snap_key(app_key, |app_snap_name| {
                let _ = crate::vm_snapshot_host::delete_snapshot(app_snap_name);
                let _ = crate::vm_snapshot_store::delete_slot(app_key);
                crate::kprintln!(
                    "[guest-app-snap] invalidated poisoned GPU snapshot '{}' after DRM minor leak/warn (next launch wakes clean from base)",
                    app_snap_name
                );
            });
        }
        if serial_all.contains("aborting restore to prevent SwiftShader fallback") {
            retry_clean_from_cold = true;
        }
        let serial_s = r.serial_out.len().saturating_sub(256);
        let serial_tail = String::from_utf8_lossy(&r.serial_out[serial_s..]);
        crate::kprintln!(
            "[guest-app-snap] '{}' restored from '{}' ({} vcpus) in {} us fork (session={} ms, cow_faults={} exits={} serial='{}')",
            target.label,
            snap_key,
            snap_vcpus,
            r.fork_us,
            total_ms,
            r.cow_faults,
            r.total_exits,
            serial_tail.trim(),
        );
    }
    if !retry_clean_from_cold {
        drop(direct_gpu_lease.take());
        let res = match res {
            Ok(r) => r,
            Err(err) => return RestoreOutcome::Finished(Err(err)),
        };
        let out_files = match workspace_files(ws_disk.as_written_bytes(), &res, Some(&target.label))
        {
            Ok(files) => files,
            Err(err) => return RestoreOutcome::Finished(Err(err)),
        };
        return RestoreOutcome::Finished(application_result(
            target,
            &out_files,
            res.exit_code,
            res.total_exits,
            &res.serial_out,
        ));
    }
    crate::live_window::forget_kept_open(id);
    if let Some(before) = before {
        crate::zygote_bridge::start_again(id, before);
    }
    crate::kprintln!(
        "[guest-app-snap] retrying '{}' cleanly from fresh guest to guarantee Venus GPU",
        target.label
    );
    RestoreOutcome::RetryCold
}
