use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::guest_memory_wait::GuestMemoryWait;
use cranos_runtime::mp_table::MAX_VM_VCPUS;

use super::super::shared::{DedicatedApGroupGuard, SmpDevices, SmpShared, VcpuRunner};
use super::super::slots::{SmpSlot, VcpuDmaPages, app_slot_entry};
use super::super::vcpu_loop::smp_vcpu_entry;
use super::service::{serve_disks, step_linux_memory_wait};
use crate::ended_programs::MemoryQuestion;
use crate::npt::NptTable;
use crate::smp::ApHandle;

pub(super) struct DedicatedLaunchCtx<'a> {
    pub(super) slot: SmpSlot,
    pub(super) handles: Vec<ApHandle>,
    pub(super) vcpu_count: usize,
    pub(super) dma_pages: [VcpuDmaPages; MAX_VM_VCPUS],
    pub(super) entry_gpa: u64,
    pub(super) initial_rsi: u64,
    pub(super) initial_rsp: u64,
    pub(super) shared: Box<SmpShared<'a>>,
    pub(super) bsp_blk_ro: Option<crate::svm_mmio::GuestDiskFile>,
    pub(super) bsp_volume: Option<crate::guest_volume::Volume>,
}

pub(super) async fn run_dedicated_guest<'a>(
    ctx: DedicatedLaunchCtx<'a>,
) -> Result<(Option<NptTable>, SmpDevices<'a>), String> {
    let DedicatedLaunchCtx {
        slot,
        handles,
        vcpu_count,
        dma_pages,
        entry_gpa,
        initial_rsi,
        initial_rsp,
        shared,
        bsp_blk_ro,
        bsp_volume,
    } = ctx;

    for (i, h) in handles.iter().enumerate() {
        shared.notify[i]
            .host_apic_id
            .store(h.apic_id, Ordering::Release);
    }
    match slot {
        SmpSlot::App(i) => {
            if let Some(id) = shared.surface {
                app_slot_entry(i)
                    .instance
                    .store(id.instance, Ordering::Release);
            }
            if let Some(vg) = shared.venus_grant {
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
                entry_gpa,
                initial_rsi,
                initial_rsp,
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
    let mut bsp_blk_file = bsp_blk_ro;
    let mut bsp_vol = bsp_volume;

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
