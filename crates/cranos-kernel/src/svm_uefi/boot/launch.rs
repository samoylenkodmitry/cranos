use alloc::string::String;
use core::sync::atomic::Ordering;

use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::guest_room::Need;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_joined_3;
use cranos_runtime::win_lifecycle::{TempDiskOverlayId, classify_uefi_disk_spec_with_mode};

use crate::cpu;
use crate::kprintln;
use crate::live_window;
use crate::svm::{ControlPagesLease, require_svm_caps};
use crate::svm_uefi::api::{
    GuestNetwork, NEXT_TEMP_DISK_OVERLAY_ID, NO_COPY, PrebuiltMemory, Role, RunningFlagGuard,
    SparseVmFramesGuard, TEMP_DISK_TRACKER, TempDiskOverlayGuard, UEFI_ACTIVE_BACKING,
    UEFI_AGENT_MODE, UEFI_GRACEFUL_SHUTDOWN_REQ, UEFI_NOBODY_WAITS, UEFI_RUNNING, UEFI_STOP_REQ,
    UEFI_STORE_REQ, UefiVmLaunchConfig,
};
use crate::svm_uefi::platform::resolve_overlay_container;
use crate::svm_uefi::processors::{PooledRun, Run};
use crate::svm_uefi::{stored, windows_base};
use crate::vm_snapshot_store::system::Missing;

use super::guest_init::{GuestBuildParams, build_guest};
use super::machine::Machine;
use super::runner::run_pooled_or_bsp;

pub(in crate::svm_uefi) async fn boot_uefi_vm_http(
    cfg: UefiVmLaunchConfig,
) -> Result<String, String> {
    let called_ns = cpu::now_nanos();
    let disk_spec = cfg.disk_spec.as_deref();
    let open_window = cfg.open_window;
    let agent_mode = cfg.agent_mode;
    if agent_mode && cfg.network == GuestNetwork::NoCard {
        return Err(String::from(
            "the agent of CranOS needs the network card of the guest",
        ));
    }
    // Without a window the guest would run for nobody.
    if open_window {
        live_window::place_for_guest()?;
    }

    let _caps = require_svm_caps()?;
    if UEFI_RUNNING
        .compare_exchange(false, true, Ordering::AcqRel, Ordering::Acquire)
        .is_err()
    {
        return Err(String::from(
            "A UEFI / Windows VM is already running (POST /vm/uefi/stop first).",
        ));
    }
    let _running_guard = RunningFlagGuard;
    UEFI_AGENT_MODE.store(agent_mode, Ordering::Release);
    *UEFI_ACTIVE_BACKING.lock() = Some(
        cfg.backing_override
            .clone()
            .unwrap_or_else(|| classify_uefi_disk_spec_with_mode(disk_spec, agent_mode)),
    );
    UEFI_STOP_REQ.store(false, Ordering::Release);
    UEFI_GRACEFUL_SHUTDOWN_REQ.store(false, Ordering::Release);
    UEFI_STORE_REQ.store(false, Ordering::Release);

    let machine = Machine::open(&cfg)?;
    let (one_container, own) = (machine.one_container(), machine.own_bytes());
    let Machine {
        fw_path,
        fw_bytes,
        fw_sha256,
        mut disk,
        mem_mib,
        ram_bytes,
    } = machine;
    // Live overlay lifetime ID stays fixed across warm resets (which retain dirty CoW pages)
    // and advances on every fresh overlay boot so a new VM warns independently.
    let overlay_id = TempDiskOverlayId(NEXT_TEMP_DISK_OVERLAY_ID.fetch_add(1, Ordering::Relaxed));
    let overlay_container = if let Some(ov) = cfg.backing_override.as_ref() {
        resolve_overlay_container(overlay_id, ov, cfg.container_label.as_deref())
    } else {
        let active_backing = disk.active_backing(disk_spec, agent_mode);
        let container =
            resolve_overlay_container(overlay_id, &active_backing, cfg.container_label.as_deref());
        *UEFI_ACTIVE_BACKING.lock() = Some(active_backing);
        container
    };
    if cfg.role != Role::Preparation {
        TEMP_DISK_TRACKER
            .lock()
            .begin_overlay(overlay_container, disk.cow_cap_pages());
    }
    let _overlay_guard = TempDiskOverlayGuard(overlay_id);
    // One stable number for launches with and without a window. The memory, the network and the window
    // of the guest have one owner, also after a restart of the guest.
    let session_id = cranos_runtime::lifecycle::allocate_id();
    let ram_layout = GuestRamLayout::new(ram_bytes);
    // The guest can use all its memory later. Then it would stand still in the middle of its work.
    let need = match cfg.role {
        Role::Desktop | Role::Container => ram_bytes + own,
        Role::Preparation => ram_bytes + own + one_container,
        Role::Programs => one_container,
    };
    // [`windows_base`] loads the copy for the programs of a person.
    let by_hand = matches!(cfg.role, Role::Desktop | Role::Container);
    if by_hand && !stored::is_there() && !windows_base::is_loading() {
        match stored::disk::load(cfg.clone()).await {
            Ok(()) | Err(Missing::NoCopy) => {}
            // The next stored guest takes the place of this copy.
            Err(why) => kprintln!("[uefi] no stored guest from the disk: {}", why.text()),
        }
    }
    // The copy for this guest does not leave the RAM.
    let uses_copy = !matches!(cfg.role, Role::Desktop | Role::Preparation);
    let _copy = uses_copy.then(stored::current).flatten();
    // Nobody waits for a preparation in the background, so other programs keep their copies.
    let _room =
        if cfg.role != Role::Preparation || !crate::win_agent_host::pending_launches().is_empty() {
            // A container holds the same reserve from its start until its end.
            let need = Need {
                start: (need - one_container) as u64,
                growth: one_container as u64,
            };
            let room = crate::guest_room::claim(session_id, need, &[], true).await?;
            crate::vm_snapshot_host::make_room(&[], room.room).await;
            Some(room)
        } else {
            crate::guest_room::check(Need {
                start: need as u64,
                growth: 0,
            })?;
            UEFI_NOBODY_WAITS.store(true, Ordering::Release);
            None
        };
    // A new copy comes from a start of its own, also when an early one is there.
    let found = if cfg.role == Role::Preparation {
        Ok(None)
    } else {
        stored::find(fw_sha256, &disk, ram_bytes, &cfg)
    };
    let (copy, copy_refused) = match found {
        Ok(copy) => (copy, String::new()),
        Err(why) => {
            kprintln!("[uefi] starts the firmware, the stored guest does not fit: {why}");
            (None, why)
        }
    };
    if cfg.role == Role::Programs && copy.is_none() {
        return Err(format_joined_3(NO_COPY, &copy_refused, ""));
    }
    let started_from = if copy.is_some() { "copy" } else { "firmware" };
    let start_reads = if let Some(copy) = &copy {
        disk.begin_with(copy.disks(), copy.read_blocks());
        let program_label = crate::win_agent_host::pending_launches()
            .into_iter()
            .next()
            .map(|(_, label)| label)
            .or_else(|| cfg.container_label.clone())
            .or_else(|| cfg.title.clone());
        let key = cranos_runtime::start_reads::key(program_label.as_deref().unwrap_or("windows"));
        disk.begin_start_reads(key).await
    } else {
        None
    };

    let control = ControlPagesLease::acquire()?;
    let pages = control.pages;
    let (guest, processors, start) = build_guest(GuestBuildParams {
        cfg: &cfg,
        fw_path,
        fw_bytes,
        fw_sha256,
        disk,
        mem_mib,
        ram_bytes,
        ram_layout,
        pages,
        copy: copy.as_deref(),
        started_from,
        copy_refused,
        overlay_id,
        session_id,
        called_ns,
    })?;

    let prebuilt = if let Some(copy_ref) = &copy
        && crate::core_tls::is_bsp()
    {
        let vm_id = crate::mem::next_sparse_vm_id();
        let frames = SparseVmFramesGuard(vm_id);
        let (npt, fb_frames, stats) = copy_ref.memory_parallel(vm_id).await?;
        Some(PrebuiltMemory {
            vm_id,
            npt,
            fb_frames,
            stats,
            frames,
        })
    } else {
        None
    };
    let guest = PooledRun::new(
        Run {
            guest,
            copy,
            prebuilt,
            now: None,
            starts: 0,
            result: None,
        },
        processors,
        start.clone(),
    );
    run_pooled_or_bsp(session_id, cfg.role, pages, guest, &start, start_reads).await
}
