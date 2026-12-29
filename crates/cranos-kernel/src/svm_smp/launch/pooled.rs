use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::cell::UnsafeCell;
use core::sync::atomic::Ordering;

use cranos_runtime::guest_memory_wait::GuestMemoryWait;
use cranos_runtime::mp_table::MAX_VM_VCPUS;
use cranos_runtime::start_record::Step;
use cranos_runtime::vcpu_sched::InitialVcpuState;
use cranos_runtime::vm_snapshot::{SNAP_FLAG_LIVE_SESSION, SnapshotCookie, VcpuSnapshot};

use super::super::channels::{BspPendingVfs, poll_pooled_vfs};
use super::super::pool;
use super::super::shared::{PooledVmGuard, SmpDevices, SmpShared};
use super::super::slots::{
    SmpSlot, VcpuDmaPages, any_other_smp_app_pending, app_slot_entry, release_smp_slot_for,
};
use super::super::snapshot::{
    PooledCaptureArgs, SmpSnapshotCaptureCfg, freeze_and_drain_pooled_vfs,
    perform_pooled_snapshot_capture,
};
use super::super::vcpu::{SnapshotVcpuRestore, VcpuExecContext};
use super::service::{serve_disks, step_linux_memory_wait};
use crate::ended_programs::MemoryQuestion;
use crate::npt::NptTable;
use crate::svm::Window;

pub(super) struct PooledLaunchCtx<'a> {
    pub(super) slot: SmpSlot,
    pub(super) slot_idx: usize,
    pub(super) vcpu_count: usize,
    pub(super) dma_pages: [VcpuDmaPages; MAX_VM_VCPUS],
    pub(super) tsc_hz: u64,
    pub(super) entry_gpa: u64,
    pub(super) initial_rsi: u64,
    pub(super) initial_rsp: u64,
    pub(super) shared: Box<SmpShared<'a>>,
    pub(super) bsp_blk_ro: Option<crate::svm_mmio::GuestDiskFile>,
    pub(super) bsp_volume: Option<crate::guest_volume::Volume>,
    pub(super) capture_cfg: Option<SmpSnapshotCaptureCfg>,
    pub(super) restore_bundle:
        Option<(Arc<crate::vm_snapshot_host::LiveVmSnapshot>, SnapshotCookie)>,
}

pub(super) async fn run_pooled_guest<'a>(
    ctx: PooledLaunchCtx<'a>,
) -> Result<(Option<NptTable>, SmpDevices<'a>), String> {
    let PooledLaunchCtx {
        slot,
        slot_idx,
        vcpu_count,
        dma_pages,
        tsc_hz,
        entry_gpa,
        initial_rsi,
        initial_rsp,
        shared,
        bsp_blk_ro,
        bsp_volume,
        capture_cfg,
        restore_bundle,
    } = ctx;

    if let Some(id) = shared.surface {
        let entry = app_slot_entry(slot_idx);
        entry.instance.store(id.instance, Ordering::Release);
        entry.surface.store(id.surface, Ordering::Release);
    }
    let mut memory = crate::guest_room::Watch::of(shared.surface, shared.sparse_vm_id);
    pool::set_background(
        slot_idx,
        shared
            .surface
            .is_some_and(|id| crate::live_window::is_hidden(id.surface)),
    );
    app_slot_entry(slot_idx)
        .save_order
        .open(capture_cfg.as_ref().is_some_and(|cfg| cfg.copies));
    if let Some(vg) = shared.venus_grant {
        // Non-sentinel value marks slot active so `gpu_bridge` dispatches to `wake_app_vcpu0`.
        crate::gpu_bridge::set_smp_client_wake_target(
            slot_idx,
            Some(0),
            vg.grant.client_generation,
        );
    }
    if let Some(service) = shared.storage_service {
        service.set_pooled_slot(Some(slot_idx));
    }
    if let Some(Window::Application(id, ..)) = shared.window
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
                entry_gpa,
                initial_rsi,
                initial_rsp,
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
    let mut bsp_blk_file = bsp_blk_ro;
    let mut bsp_vol = bsp_volume;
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
            let copy = shared.snapshot_req_flags.load(Ordering::Acquire) & SNAP_FLAG_LIVE_SESSION
                == 0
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
            if coalesce_until == 0 || now >= coalesce_until || any_other_smp_app_pending(slot_idx) {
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
    Ok((npt, devices))
}
