use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::{AtomicBool, AtomicU32, AtomicU64, Ordering};

use cranos_runtime::ap_service::ReplyWait;
use cranos_runtime::cow_in_flight::CowInFlight;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory_wait::{GuestMemoryWait, MemoryWaitAction, ParkedVcpuMask};
use cranos_runtime::mp_table::{GPU_SERVICE_MAX_VCPUS, MAX_VM_VCPUS};
use cranos_runtime::page_change::Changes;
use cranos_runtime::start_record::{Part, StartRecord, Step};
use cranos_runtime::storage_rpc::PooledVfsChannel;
use cranos_runtime::surface::Binding;
use cranos_runtime::vcpu_sched::InitialVcpuState;
use cranos_runtime::vm_snapshot::{SNAP_FLAG_LIVE_SESSION, SnapshotCookie, VcpuSnapshot};

use super::channels::{BspPendingVfs, BspVmProxy, VcpuNotify, poll_pooled_vfs, wake_vcpu_mask};
use super::pool;
use super::shared::{DedicatedApGroupGuard, PooledVmGuard, SmpDevices, SmpShared, VcpuRunner};
use super::slots::{
    PAGE_WAITS, ReservationMode, SMP_APP_BLK_CHANNELS, SMP_APP_VOL_CHANNELS, SMP_EXIT_STATS,
    SMP_SVC_DONE, SMP_SVC_EXIT_STATS, SMP_SVC_STATS_READY, SmpSlot, SmpVcpuReservation,
    any_other_smp_app_pending, app_slot_entry, ensure_vcpu_dma_pages, release_smp_slot_for,
};
use super::snapshot::{
    PooledCaptureArgs, SmpSnapshotCaptureCfg, freeze_and_drain_pooled_vfs,
    perform_pooled_snapshot_capture,
};
use super::vcpu::{SnapshotVcpuRestore, VcpuExecContext};
use super::vcpu_loop::smp_vcpu_entry;
use crate::ended_programs::MemoryQuestion;
use crate::mem;
use crate::npt::NptTable;
use crate::smp::ApHandle;
use crate::storage_bridge::Service;
use crate::svm::{SvmProbePages, Window};
use crate::sync::{CachePadded, SpinMutex};

pub(crate) struct SmpRunArgs<'a> {
    /// The begin of the work for this guest.
    pub asked_ns: u64,
    pub reservation: SmpVcpuReservation,
    pub pages: &'static SvmProbePages,
    pub mem: Arc<GuestMemTable>,
    pub sparse_vm_id: Option<SparseVmId>,
    pub npt_root_pa: u64,
    pub entry_gpa: u64,
    pub initial_rsi: u64,
    pub initial_rsp: u64,
    pub window: Option<Window>,
    pub surface: Option<Binding>,
    pub direct_gpu: bool,
    pub gpu_service_ctrl: bool,
    pub storage_service: Option<&'static Service>,
    pub venus_grant: Option<crate::gpu_bridge::VenusGuestInfo>,
    pub npt: Option<NptTable>,
    pub devices: SmpDevices<'a>,
    pub bsp_blk_ro: Option<crate::svm_mmio::GuestDiskFile>,
    pub bsp_volume: Option<crate::guest_volume::Volume>,
    pub snapshot_capture: Option<SmpSnapshotCaptureCfg>,
    pub snapshot_restore: Option<(Arc<crate::vm_snapshot_host::LiveVmSnapshot>, SnapshotCookie)>,
}

fn step_linux_memory_wait(
    shared: &SmpShared<'_>,
    mem_wait: &mut GuestMemoryWait,
    memory_question: &mut Option<MemoryQuestion>,
) {
    if let Some(service) = shared.storage_service {
        service.tell_memory_wait();
        return;
    }
    if !shared.memory_wait.load(Ordering::Acquire) {
        return;
    }
    let now_ns = crate::cpu::now_nanos();
    if !mem_wait.is_waiting()
        && mem_wait.on_oom_fault(now_ns) == MemoryWaitAction::EnterPause
        && let Some(slot_idx) = shared.pooled_slot
    {
        pool::set_still(slot_idx, true);
    }
    if memory_question.is_none()
        && mem_wait.asks(now_ns)
        && crate::storage_bridge::cache_comes_ns().is_none()
        && let Some(binding) = shared.surface
    {
        let label = crate::live_window::guest_label(binding);
        let name = if label.is_empty() {
            "Linux program"
        } else {
            label.as_str()
        };
        crate::kprintln!(
            "[svm-smp] '{name}' stands still: {} MiB are free",
            mem::free_guest_ram_bytes() >> 20
        );
        let is_app = matches!(shared.window, Some(Window::Application(..)));
        *memory_question = Some(MemoryQuestion::new_linux(binding, name, is_app));
    }
    mem_wait.set_ending(shared.is_ending());
    let can_grow = shared
        .npt
        .try_lock()
        .is_none_or(|guard| guard.as_ref().is_none_or(NptTable::can_grow));
    if mem_wait.poll(now_ns, mem::free_guest_ram_bytes(), can_grow) == MemoryWaitAction::Resume {
        let had_question = memory_question.take().is_some();
        if let SmpSlot::App(slot_idx) = shared.slot {
            app_slot_entry(slot_idx)
                .waits_memory
                .store(false, Ordering::Release);
        }
        shared.memory_wait.store(false, Ordering::SeqCst);
        // The first processor starts the disk requests that found no memory.
        shared.vcpu0_dev_irq_hint.store(true, Ordering::SeqCst);
        if let Some(slot_idx) = shared.pooled_slot {
            if !app_slot_entry(slot_idx)
                .external_still
                .load(Ordering::Acquire)
            {
                pool::set_still(slot_idx, false);
            }
            let parked = shared.memory_wait_parked.take_all();
            wake_vcpu_mask(slot_idx, parked as u8 | 1);
        } else {
            let _ = shared.memory_wait_parked.take_all();
            shared.wake_all_aps();
        }
        if had_question {
            crate::kprintln!(
                "[svm-smp] Linux guest has memory and goes on ({} MiB free)",
                mem::free_guest_ram_bytes() >> 20
            );
        }
    }
}

fn serve_disks(
    slot_idx: usize,
    shared: &SmpShared<'_>,
    file: &mut Option<crate::svm_mmio::GuestDiskFile>,
    volume: &mut Option<crate::guest_volume::Volume>,
) -> bool {
    let image = &SMP_APP_BLK_CHANNELS[slot_idx];
    let came = file
        .as_ref()
        .is_some_and(|file| file.step_start(shared.start.picture()));
    let mut ended = file.as_mut().is_some_and(|file| image.service_once(file));
    if ended {
        let [bytes, ns, until_taken] = image.last_reply();
        shared.start.mark(Step::Read, crate::cpu::now_nanos);
        shared.start.read(bytes, ns);
        shared.start.part(Part::Taken, || until_taken);
    }
    ended |= volume
        .as_mut()
        .is_some_and(|volume| SMP_APP_VOL_CHANNELS[slot_idx].service_volume_once(volume));
    ended |= shared
        .storage_service
        .is_some_and(|service| service.disks.step());
    if ended && !shared.blk_wait.is_taken() {
        shared.complete_blk();
    }
    ended || came
}

pub(crate) async fn run_smp_guest<'a>(
    mut args: SmpRunArgs<'a>,
) -> Result<(Option<NptTable>, SmpDevices<'a>), String> {
    let slot = args.reservation.slot();
    let vcpu_count = args.reservation.len();
    let max_vcpus = match slot {
        SmpSlot::App(_) => MAX_VM_VCPUS,
        SmpSlot::GpuService => GPU_SERVICE_MAX_VCPUS,
    };
    if !(2..=max_vcpus).contains(&vcpu_count) {
        return Err(String::from("invalid SMP vCPU handle count"));
    }
    let dma_pages = ensure_vcpu_dma_pages(slot)?;
    let mode = args.reservation.take_mode();
    let pooled_slot = match (&mode, slot) {
        (ReservationMode::Pooled { active: true, .. }, SmpSlot::App(i)) => Some(i),
        _ => None,
    };
    if args.direct_gpu || args.gpu_service_ctrl || args.venus_grant.is_some() {
        crate::power::pre_spin_for_gpu_workload();
    }

    match slot {
        SmpSlot::App(i) => {
            SMP_EXIT_STATS.reset();
            PAGE_WAITS.reset();
            SMP_APP_BLK_CHANNELS[i].reset();
            SMP_APP_VOL_CHANNELS[i].reset();
        }
        SmpSlot::GpuService => {
            SMP_SVC_EXIT_STATS.reset();
            crate::gpu_bridge::reset_service_ipi_skipped();
            SMP_SVC_STATS_READY.store(true, Ordering::Release);
            SMP_SVC_DONE.store(false, Ordering::Release);
        }
    }
    // The console of a storage guest gets a byte only after a wake, so nobody looks at it each millisecond.
    let has_gpu_ctrl = args.devices.mmio_bus.has_gpu_ctrl() && args.storage_service.is_none();
    let start = Arc::new(StartRecord::new(args.asked_ns));
    args.devices.mmio_bus.record(&start);
    let demand_bitmap = args.npt.as_ref().and_then(NptTable::demand_bitmap);
    let cow_bitmap = args.npt.as_ref().and_then(NptTable::cow_bitmap);
    let tsc_hz = crate::cpu::tsc_hz();
    let restore_bundle = args.snapshot_restore.take();
    let capture_cfg = args.snapshot_capture.take();
    let is_cow_restore = restore_bundle.is_some();

    // If restoring a multi-vCPU snapshot, restore platform devices + inject per-clone cookie now.
    let restore_now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    if let Some((ref snap, ref cookie)) = restore_bundle
        && let Some(ref plat) = snap.manifest.platform
    {
        args.devices.pic_imr = snap.manifest.device.pic_master_imr;
        args.devices.pic_vec_base = snap.manifest.device.pic_master_vec;
        args.devices.pic_icw_step = plat.pic_icw_step;
        args.devices.pic_has_icw4 = plat.pic_has_icw4;
        args.devices.uart.restore_state(
            snap.manifest.device.uart_ier,
            snap.manifest.device.uart_lcr,
            plat.uart_mcr,
            plat.uart_scr,
        );
        args.devices.pit.restore_state(
            plat.pit_access,
            plat.pit_periodic,
            plat.pit_period,
            restore_now_tsc,
        );
        args.devices.mmio_bus.restore_virtio(&plat.virtio_devs);
        if plat.cookie_gpa != 0
            && let Some(npt) = args.npt.as_mut()
        {
            crate::vm_snapshot_host::inject_cookie(
                npt,
                &args.mem,
                args.sparse_vm_id,
                plat.cookie_gpa,
                snap.cookie_version(),
                cookie,
                || {},
            )?;
        }
    }

    let shared = Box::new(SmpShared {
        slot,
        pooled_slot,
        mem: args.mem,
        sparse_vm_id: args.sparse_vm_id,
        vcpu_count: vcpu_count as u8,
        npt_root_pa: args.npt_root_pa,
        iopm_pa: args.pages.iopm_pa,
        msrpm_pa: args.pages.msrpm_pa,
        tsc_hz,
        window: args.window,
        surface: args.surface,
        start,
        direct_gpu: args.direct_gpu,
        gpu_service_ctrl: args.gpu_service_ctrl,
        storage_service: args.storage_service,
        has_gpu_ctrl,
        venus_grant: args.venus_grant,
        npt: CachePadded::new(SpinMutex::new(args.npt)),
        demand_bitmap,
        cow_bitmap,
        cow_in_flight: CowInFlight::new(),
        npt_gen: CachePadded::new(Changes::new()),
        has_deferred_frees: AtomicBool::new(false),
        deferred_frees: SpinMutex::new(Vec::new()),
        vcpu0_pit_runs: AtomicBool::new(args.devices.pit_runs()),
        vcpu0_dev_irq_hint: CachePadded::new(AtomicBool::new(true)),
        blk_wait: CachePadded::new(ReplyWait::new()),
        devices: CachePadded::new(SpinMutex::new(args.devices)),
        stop: AtomicBool::new(false),
        memory_wait: AtomicBool::new(false),
        memory_wait_parked: ParkedVcpuMask::new(),
        live_vcpus: AtomicU32::new(vcpu_count as u32),
        cow_active: AtomicBool::new(is_cow_restore),
        snapshot_freeze: AtomicBool::new(false),
        snapshot_req_vcpu: AtomicU32::new(u32::MAX),
        snapshot_req_cookie_gva: AtomicU64::new(0),
        snapshot_req_flags: AtomicU64::new(0),
        snapshot_req_cr3: AtomicU64::new(0),
        snapshot_req_next_rip: AtomicU64::new(0),
        notify: [const { VcpuNotify::new() }; MAX_VM_VCPUS],
        proxy: BspVmProxy::new(slot),
        pooled_vfs: SpinMutex::new(PooledVfsChannel::new()),
        handed_vfs: SpinMutex::new(None),
    });

    if let Some(slot_idx) = pooled_slot {
        if let Some(id) = args.surface {
            let entry = app_slot_entry(slot_idx);
            entry.instance.store(id.instance, Ordering::Release);
            entry.surface.store(id.surface, Ordering::Release);
        }
        let mut memory = crate::guest_room::Watch::of(args.surface, args.sparse_vm_id);
        pool::set_background(
            slot_idx,
            args.surface
                .is_some_and(|id| crate::live_window::is_hidden(id.surface)),
        );
        app_slot_entry(slot_idx)
            .save_order
            .open(capture_cfg.as_ref().is_some_and(|cfg| cfg.copies));
        if let Some(vg) = args.venus_grant {
            // Non-sentinel value marks slot active so `gpu_bridge` dispatches to `wake_app_vcpu0`.
            crate::gpu_bridge::set_smp_client_wake_target(
                slot_idx,
                Some(0),
                vg.grant.client_generation,
            );
        }
        if let Some(service) = args.storage_service {
            service.set_pooled_slot(Some(slot_idx));
        }
        if let Some(Window::Application(id, ..)) = args.window
            && crate::zygote_bridge::is_zygote_host(id)
        {
            crate::zygote_bridge::set_group_pooled_slot(id, Some(slot_idx));
        }

        let (vcpus, init_states): (
            Box<[UnsafeCell<VcpuExecContext>]>,
            Option<[InitialVcpuState; MAX_VM_VCPUS]>,
        ) = if let Some((ref snap, _)) = restore_bundle
            && let Some(ref plat) = snap.manifest.platform
        {
            let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
            let intercept_xsetbv = crate::svm::probe_host_xsave_avx().is_some();
            let mut states = [InitialVcpuState::WaitingSipi; MAX_VM_VCPUS];
            let mut vec: Vec<UnsafeCell<VcpuExecContext>> = Vec::with_capacity(vcpu_count);
            for i in 0..vcpu_count {
                let vc_snap = snap
                    .manifest
                    .vcpus
                    .get(i)
                    .cloned()
                    .unwrap_or_else(|| VcpuSnapshot {
                        vcpu_id: i as u8,
                        ..VcpuSnapshot::default()
                    });
                let meta = plat.smp_vcpus.get(i);
                if let Some(m) = meta {
                    shared.notify[i].ldr.store(m.lapic.ldr, Ordering::Release);
                    shared.notify[i].restore_irr(m.irr);
                    if m.initialized {
                        shared.notify[i].sipi_vector.store(0, Ordering::Release);
                    }
                    states[i] = if !m.initialized {
                        InitialVcpuState::WaitingSipi
                    } else {
                        // Start every initialized vCPU Runnable so its first 1-us slice
                        // drains IRR/timers/vcpu0 IRQs and registers its exact LAPIC timer
                        // deadline in the pool scheduler instead of stranding in Halted.
                        InitialVcpuState::Runnable
                    };
                } else {
                    states[i] = if i == 0 {
                        InitialVcpuState::Runnable
                    } else {
                        InitialVcpuState::WaitingSipi
                    };
                }
                vec.push(UnsafeCell::new(unsafe {
                    VcpuExecContext::from_snapshot(
                        i as u8,
                        dma_pages[i].vmcb_pa,
                        1,
                        &shared,
                        &vc_snap,
                        meta,
                        SnapshotVcpuRestore {
                            capture_tsc: plat.capture_tsc,
                            capture_hz: snap.manifest.tsc_hz,
                            now_tsc,
                            intercept_xsetbv,
                        },
                    )
                }));
            }
            let cap_vcpu = plat.smp_vcpus.iter().position(|m| m.capturing).unwrap_or(0);
            crate::kprintln!(
                "[vm-snapshot-smp] restoring '{}' ({} vcpus, cap_vcpu={}, pic_imr={:#x}, pic_vec={:#x}, cookie_gpa={:#x})",
                snap.name,
                vcpu_count,
                cap_vcpu,
                snap.manifest.device.pic_master_imr,
                snap.manifest.device.pic_master_vec,
                plat.cookie_gpa,
            );
            (vec.into_boxed_slice(), Some(states))
        } else {
            let mut vec: Vec<UnsafeCell<VcpuExecContext>> = Vec::with_capacity(vcpu_count);
            for (i, page) in dma_pages.iter().enumerate().take(vcpu_count) {
                vec.push(UnsafeCell::new(VcpuExecContext::new(
                    i as u8,
                    page.vmcb_pa,
                    1,
                    args.entry_gpa,
                    args.initial_rsi,
                    args.initial_rsp,
                    tsc_hz,
                )));
            }
            (vec.into_boxed_slice(), None)
        };
        let shared_static_ptr: *const SmpShared<'static> = core::ptr::from_ref(&*shared).cast();
        let vcpus_ptr = (&*vcpus) as *const [UnsafeCell<VcpuExecContext>];
        let attach_res = if let Some(ref states) = init_states {
            pool::attach_pooled_vm_with_states(
                slot_idx,
                &states[..vcpu_count],
                shared_static_ptr,
                vcpus_ptr,
            )
        } else {
            pool::attach_pooled_vm(slot_idx, vcpu_count, shared_static_ptr, vcpus_ptr)
        };
        if let Err(err) = attach_res {
            crate::gpu_bridge::set_smp_client_wake_apic(slot_idx, None);
            release_smp_slot_for(slot);
            return Err(err);
        }

        shared.start.mark(Step::Runs, crate::cpu::now_nanos);

        // Declared BEFORE `pool_guard` so async cancellation drops `pool_guard` first (quiescing
        // every pool AP worker) before BSP releases `vcpus`, `shared`, ext4 file, or volume lease.
        let mut bsp_blk_file = args.bsp_blk_ro;
        let mut bsp_vol = args.bsp_volume;
        let pool_guard = PooledVmGuard {
            slot_idx,
            shared: &shared,
        };
        // Declared AFTER `pool_guard` so async cancellation cancels any broker ticket and removes
        // any active memory-wait panel first, before `pool_guard` aborts the channel and quiesces APs.
        let mut bsp_vfs: Option<BspPendingVfs> = None;
        let mut mem_wait = GuestMemoryWait::default_linux();
        let mut memory_question: Option<MemoryQuestion> = None;

        while !shared.stop.load(Ordering::Acquire) {
            step_linux_memory_wait(&shared, &mut mem_wait, &mut memory_question);
            if shared.snapshot_freeze.load(Ordering::Acquire) {
                let t0 = crate::cpu::now_nanos();
                // The end of a session can end a guest without a copy of its memory.
                let copy =
                    shared.snapshot_req_flags.load(Ordering::Acquire) & SNAP_FLAG_LIVE_SESSION == 0
                        || app_slot_entry(slot_idx).save_order.wants_copy();
                let (vfs_action, saved_home) = freeze_and_drain_pooled_vfs(
                    slot_idx,
                    &shared,
                    copy,
                    &mut bsp_blk_file,
                    &mut bsp_vol,
                    &mut bsp_vfs,
                )
                .await;
                let exited = unsafe {
                    perform_pooled_snapshot_capture(
                        slot_idx,
                        &shared,
                        &vcpus,
                        PooledCaptureArgs {
                            copy,
                            saved_home,
                            vfs_action,
                            capture_cfg: capture_cfg.as_ref(),
                            t0,
                        },
                    )
                };
                if exited {
                    break;
                }
            }
            let batch_deadline = crate::cpu::now_nanos().saturating_add(2_000_000);
            let mut coalesce_until = 0u64;
            loop {
                let mut did_work = serve_disks(slot_idx, &shared, &mut bsp_blk_file, &mut bsp_vol);
                if shared.proxy.service_once() {
                    did_work = true;
                }
                if poll_pooled_vfs(slot_idx, &shared, &mut bsp_vfs) {
                    did_work = true;
                }
                let now = crate::cpu::now_nanos();
                if did_work {
                    if now >= batch_deadline {
                        break;
                    }
                    // Coalesce bursty back-to-back block reads/writes without yielding to the
                    // full desktop tick between consecutive 4 KiB ext4 requests.
                    coalesce_until = now.saturating_add(150_000).min(batch_deadline);
                    continue;
                }
                if coalesce_until == 0
                    || now >= coalesce_until
                    || any_other_smp_app_pending(slot_idx)
                {
                    break;
                }
                core::hint::spin_loop();
            }
            crate::gpu_bridge::drain_pending_fb_updates();
            let _ = pool::reap_drained_workers();
            memory.look();
            cranos_runtime::checkpoint().await;
        }

        drop(memory_question);
        drop(bsp_vfs);
        drop(pool_guard);
        drop(vcpus);
        shared.drain_deferred_frees();
        crate::gpu_bridge::drain_pending_fb_updates();

        let npt = shared.npt.lock().take();
        let shared = *shared;
        let devices = shared.devices.into_inner().into_inner();
        return Ok((npt, devices));
    }

    let handles = match mode {
        ReservationMode::Dedicated(h) => h,
        ReservationMode::Pooled { .. } => {
            release_smp_slot_for(slot);
            return Err(String::from("invalid dedicated SMP reservation"));
        }
    };
    for (i, h) in handles.iter().enumerate() {
        shared.notify[i]
            .host_apic_id
            .store(h.apic_id, Ordering::Release);
    }
    match slot {
        SmpSlot::App(i) => {
            if let Some(id) = args.surface {
                app_slot_entry(i)
                    .instance
                    .store(id.instance, Ordering::Release);
            }
            if let Some(vg) = args.venus_grant {
                crate::gpu_bridge::set_smp_client_wake_target(
                    i,
                    Some(handles[0].apic_id),
                    vg.grant.client_generation,
                );
            }
        }
        SmpSlot::GpuService => {
            crate::gpu_bridge::set_service_wake_apic(Some(handles[0].apic_id));
            crate::gpu_bridge::set_service_dedicated_ap(true);
        }
    }

    let runners = {
        let shared_static_ptr: *const SmpShared<'static> = core::ptr::from_ref(&*shared).cast();
        let mut runners: Vec<VcpuRunner> = Vec::with_capacity(vcpu_count);
        for (i, &h) in handles.iter().enumerate() {
            runners.push(VcpuRunner {
                shared: shared_static_ptr,
                vcpu_id: i as u8,
                host_apic_id: h.apic_id,
                pages: dma_pages[i],
                entry_gpa: args.entry_gpa,
                initial_rsi: args.initial_rsi,
                initial_rsp: args.initial_rsp,
            });
        }
        let runners = runners.into_boxed_slice();
        let mut dispatch: [(ApHandle, extern "C" fn(*mut ()), *mut ()); MAX_VM_VCPUS] =
            [(handles[0], smp_vcpu_entry, core::ptr::null_mut()); MAX_VM_VCPUS];
        for (i, &h) in handles.iter().enumerate() {
            dispatch[i] = (
                h,
                smp_vcpu_entry,
                (&runners[i] as *const VcpuRunner) as *mut (),
            );
        }
        unsafe { crate::smp::start_dedicated_aps(&dispatch[..vcpu_count]) };
        runners
    };

    // Declared BEFORE `ap_guard` so async cancellation drops `ap_guard` first (aborting the
    // channels and joining every AP) before BSP releases the ext4 file or NVMe volume lease.
    let mut bsp_blk_file = args.bsp_blk_ro;
    let mut bsp_vol = args.bsp_volume;

    // Declared AFTER `shared`, `runners`, and BSP storage handles so async cancellation drops
    // `memory_question` and `ap_guard` first, stopping and joining every AP core before cleanup.
    let ap_guard = DedicatedApGroupGuard {
        handles,
        shared: &shared,
    };
    let mut mem_wait = GuestMemoryWait::default_linux();
    let mut memory_question: Option<MemoryQuestion> = None;

    let boot_start_ns = crate::cpu::now_nanos();
    let mut next_bar1_verify_ns = boot_start_ns.saturating_add(1_500_000_000);
    while !ap_guard.handles.iter().all(|&h| crate::smp::is_ap_done(h)) {
        step_linux_memory_wait(&shared, &mut mem_wait, &mut memory_question);
        let batch_deadline = crate::cpu::now_nanos().saturating_add(2_000_000);
        match slot {
            SmpSlot::GpuService => {
                if let Some(ref mut file) = bsp_blk_file {
                    while crate::svm::AP_GPU_BLK_CHANNEL.service_once(file) {
                        if !shared.blk_wait.is_taken() {
                            shared.complete_blk();
                        }
                        if crate::cpu::now_nanos() >= batch_deadline {
                            break;
                        }
                        // Catch immediate sequential block reads during boot without sleeping.
                        let wait_until = crate::cpu::now_nanos().saturating_add(150_000);
                        while !crate::svm::AP_GPU_BLK_CHANNEL.has_pending()
                            && !ap_guard.handles.iter().all(|&h| crate::smp::is_ap_done(h))
                            && crate::cpu::now_nanos() < wait_until
                        {
                            core::hint::spin_loop();
                        }
                    }
                }
                if crate::gpu_bridge::is_service_stopping() {
                    shared.stop.store(true, Ordering::Release);
                    shared.wake_all_aps();
                }
            }
            SmpSlot::App(i) => loop {
                let mut did_work = serve_disks(i, &shared, &mut bsp_blk_file, &mut bsp_vol);
                if shared.proxy.service_once() {
                    did_work = true;
                }
                if !did_work || crate::cpu::now_nanos() >= batch_deadline {
                    break;
                }
            },
        }
        let now_ns = crate::cpu::now_nanos();
        if shared.direct_gpu && !crate::fb::bar1_writes_allowed() && now_ns >= next_bar1_verify_ns {
            next_bar1_verify_ns = now_ns.saturating_add(500_000_000);
            // Non-blocking try_lock prevents AB-BA deadlock if an AP holds `devices` while
            // waiting for BSP to service `SMP_APP_BLK_CHANNEL` or `SMP_APP_VOL_CHANNEL`.
            let bar1 = shared.devices.try_lock().and_then(|dev| {
                dev.pci_rt
                    .as_ref()
                    .and_then(crate::pci_passthrough::GpuPassthroughRuntime::primary_bar1_mapping)
            });
            if bar1.is_some() {
                crate::fb::try_verify_service_bar1_console(bar1);
            }
        }
        crate::gpu_bridge::drain_pending_fb_updates();
        cranos_runtime::checkpoint().await;
    }

    drop(memory_question);
    drop(ap_guard);
    drop(runners);
    shared.drain_deferred_frees();
    crate::gpu_bridge::drain_pending_fb_updates();

    let npt = shared.npt.lock().take();
    let shared = *shared;
    let devices = shared.devices.into_inner().into_inner();
    Ok((npt, devices))
}
