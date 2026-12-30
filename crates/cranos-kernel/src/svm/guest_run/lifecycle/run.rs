use alloc::string::String;
use alloc::sync::Arc;

use cranos_runtime::guest::Window;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::iommu_domain::TeardownReset;

use crate::mem;
use crate::pci_passthrough::GpuPassthroughRuntime;
use crate::svm::hw::{GuestRunResult, require_svm_caps};
use crate::svm::vm_exec::GuestLaunch;

use super::super::mmio_setup::{MmioSetupArgs, PreparedMmio, configure_mmio_bus};
use super::super::ram_setup::{AcquiredGuestRam, acquire_guest_ram, attach_pci_runtime};
use super::super::teardown::{TeardownArgs, teardown_guest_run};
use super::super::vmcb_init::{VmcbInitArgs, init_vmcb_and_guest_memory};
use super::dispatch::{ExecDispatchArgs, dispatch_vcpu_exec};
use super::hardware::{
    acquire_display_outer_guard, build_guest_npt, build_mem_table, initial_scrub_bytes,
    log_iommu_teardown, log_ram_scrub_timing, reconcile_bar1_console_overlap, scrub_guest_ram,
    validate_guest_image_bounds,
};
use super::types::RunGuestExtras;

pub(in crate::svm) async unsafe fn run_guest_sliced_ex(
    launch: GuestLaunch<'_>,
    setup_hook: impl FnOnce(&GuestMemTable),
    inspect_hook: impl FnOnce(&GuestMemTable),
    cooperative: bool,
    window: Option<Window>,
    mut extras: RunGuestExtras,
) -> Result<GuestRunResult, String> {
    let surface = window.map(Window::binding);
    let GuestLaunch {
        mem_mib,
        load_gpa,
        entry_gpa,
        initial_rdi,
        initial_rsi,
        initial_rsp,
        linux_gdt,
        image,
        input_events,
        blk_ro,
        blk_rw,
        console_rx,
        max_exits,
        deadline_ns,
        gpu_iommu,
        pci_passthrough,
        gpu_service_ctrl,
        direct_gpu,
        dedicated_ap,
        smp_vcpus,
        mut venus_lease,
        local_venus,
    } = launch;
    let _caps = require_svm_caps()?;
    // Keep immutable snapshot Arc alive strictly longer than `dynamic_npt` and `ram` (reverse drop order).
    let restore_snap_keep = extras.snapshot_restore.as_ref().map(|(s, _)| Arc::clone(s));
    let AcquiredGuestRam {
        use_demand_ram,
        use_sparse_ram,
        control_lease,
        ram,
        restored_npt,
        fork_us,
    } = acquire_guest_ram(
        mem_mib,
        gpu_iommu.is_some(),
        extras.demand_premap.is_some(),
        extras.snapshot_capture.is_some() || extras.smp_snapshot_capture.is_some(),
        extras.snapshot_restore.as_ref().map(|(s, _)| s),
    )?;
    let pages = control_lease.pages;
    let ram_size = ram.size_bytes();
    let ram_layout = GuestRamLayout::new(ram_size);
    let sparse_vm_id = ram.sparse_vm_id();
    let scrub_bytes = initial_scrub_bytes(use_demand_ram, ram_layout, ram_size);
    // The arena may have held a different guest or model. For IOMMU passthrough guests, clear
    // every byte upfront before granting device DMA access. For non-IOMMU demand-paged guests,
    // allocate and zero only the first 2 MiB frame upfront from `FramePool`
    // and lazily claim/zero each remaining 2 MiB frame on first VMEXIT_NPF or host DMA write.
    // For CoW snapshot restores, zero bytes are scrubbed (0 ms).
    let scrub_start_ns = crate::cpu::now_nanos();
    let (scrub_workers, used_async_ap_scrub) =
        scrub_guest_ram(&ram, scrub_bytes, cooperative, gpu_service_ctrl).await;
    // Outer display guard outlives `iommu_guard` so host BAR1 stays suspended through PCI probe,
    // runtime (unless NVIDIA console preservation is verified), and FLR teardown, then restores
    // only after `iommu_guard` completes FLR without quarantine and physical BAR1 is verified.
    let mut display_outer_guard =
        acquire_display_outer_guard(pci_passthrough.as_ref(), gpu_service_ctrl)?;
    let iommu_guard = match gpu_iommu {
        Some(info) => {
            let (phys_base, lease) = ram
                .contiguous_lease()
                .ok_or_else(|| String::from("IOMMU passthrough requires contiguous guest RAM"))?;
            Some(
                crate::iommu::GpuIsolationGuard::attach_active_with_quarantine(
                    info,
                    phys_base,
                    ram_size,
                    move |_, _, _| mem::quarantine_vm_arena(lease),
                )?,
            )
        }
        None => None,
    };
    // Drop order (reverse of declaration) is critical for async cancellation safety:
    //   1. display_inner_guard drops first: re-suspends direct host BAR1 writes before PCI teardown.
    //   2. pci_rt drops second: silences physical MSI/MSI-X and revokes BUS_MASTER.
    //   3. dynamic_npt drops third: frees 4 KiB NPT tables after VMRUN is no longer active
    //      (and before `venus_lease` drops, ensuring no cancelled app guest retains stale blob PTEs).
    //   4. iommu_guard drops fourth: runs in-domain DMA drain + FLR and restores DTEs (or quarantines).
    //   5. display_outer_guard drops fifth: verifies post-FLR BAR1 aperture and redraws desktop.
    //   6. ram drops sixth: returns contiguous or sparse guest RAM to `FramePool`.
    //   7. venus_lease drops last: detaches from VenusBridge and stops GPU-service VM if last client.
    let mut dynamic_npt = build_guest_npt(
        restored_npt,
        sparse_vm_id,
        &ram,
        ram_layout,
        scrub_bytes,
        use_demand_ram,
        pci_passthrough.is_some() || venus_lease.is_some() || local_venus.is_some(),
    )?;
    log_ram_scrub_timing(
        extras.snapshot_restore.is_some(),
        scrub_bytes,
        ram_size,
        use_sparse_ram,
        scrub_workers,
        used_async_ap_scrub,
        scrub_start_ns,
    );
    let mem_table = build_mem_table(dynamic_npt.as_ref(), &ram, ram_size);
    let mut pci_rt = attach_pci_runtime(
        pci_passthrough,
        dynamic_npt.as_mut(),
        iommu_guard.is_some(),
        ram_size,
    )?;
    let (exact_bar1_overlap, display_inner_guard) =
        reconcile_bar1_console_overlap(pci_rt.as_ref(), &mut display_outer_guard);

    validate_guest_image_bounds(
        extras.snapshot_restore.is_some(),
        load_gpa,
        image.len(),
        ram_layout,
    )?;

    let mut mmio_bus = crate::svm_mmio::MmioBus::new_with_rw(blk_ro, blk_rw, console_rx);
    let _service_backing_guard = if gpu_service_ctrl {
        mmio_bus.enable_gpu_ctrl();
        let (phys_base, _) = ram
            .contiguous_lease()
            .ok_or_else(|| String::from("GPU service requires contiguous guest RAM"))?;
        let bar1 = pci_rt
            .as_ref()
            .and_then(GpuPassthroughRuntime::primary_bar1_mapping);
        Some(crate::gpu_bridge::attach_service_backing(
            phys_base,
            ram_size as u64,
            bar1,
        )?)
    } else {
        None
    };
    let PreparedMmio {
        local_venus_pump,
        venus_grant,
        bsp_volume,
    } = configure_mmio_bus(
        &mut mmio_bus,
        &mut dynamic_npt,
        &mut pci_rt,
        &mut venus_lease,
        MmioSetupArgs {
            use_demand_ram,
            ram_size,
            initial_scrub_bytes: scrub_bytes,
            sparse_vm_id,
            window,
            dedicated_ap_apic_id: dedicated_ap.as_ref().map(|(apic, _)| *apic),
            smp_slot: smp_vcpus.as_ref().map(|(res, _)| res.slot()),
            smp_first_apic: smp_vcpus.as_ref().and_then(|(res, _)| res.first_apic_id()),
            smp_snapshot_capture: extras.smp_snapshot_capture.as_ref(),
            snapshot_restore: extras.snapshot_restore.as_ref().map(|(s, _)| s),
            storage_service: extras
                .storage_service
                .as_ref()
                .map(|(service, slots)| (*service, slots.as_slice())),
            builder_cache: extras.builder_cache,
            builder_toolchain: extras.builder_toolchain,
            local_venus,
        },
    )
    .await?;

    let vmcb_init = init_vmcb_and_guest_memory(
        VmcbInitArgs {
            pages,
            ram_size,
            ram_layout,
            sparse_vm_id,
            load_gpa,
            entry_gpa,
            initial_rdi,
            initial_rsi,
            initial_rsp,
            linux_gdt,
            image,
            demand_premap: extras.demand_premap,
            cooperative,
            window,
            gpu_service_ctrl,
            direct_gpu,
            has_smp_vcpus: smp_vcpus.is_some(),
            has_pci_rt: pci_rt.is_some(),
            exact_bar1_overlap,
            display_outer_gen: display_outer_guard.as_ref().and_then(|o| o.generation),
            bar1_spec: pci_rt
                .as_ref()
                .and_then(GpuPassthroughRuntime::primary_bar1_spec),
        },
        &mem_table,
        &mut dynamic_npt,
        &mut mmio_bus,
        extras.snapshot_restore.as_ref(),
        setup_hook,
    )?;

    let outcome = dispatch_vcpu_exec(ExecDispatchArgs {
        display_inner_guard,
        pci_rt,
        dynamic_npt,
        mmio_bus,
        local_venus_pump,
        smp_vcpus,
        pages,
        mem: Arc::clone(&mem_table),
        sparse_vm_id,
        vmcb_init,
        entry_gpa,
        initial_rsi,
        initial_rsp,
        window,
        surface,
        direct_gpu,
        gpu_service_ctrl,
        storage_service: extras.storage_service.map(|(service, _)| service),
        venus_grant,
        input_events,
        bsp_volume,
        asked_ns: extras.asked_ns,
        cooperative,
        linux_gdt,
        max_exits,
        deadline_ns,
        dedicated_ap,
        snapshot_capture: extras.snapshot_capture,
        smp_snapshot_capture: extras.smp_snapshot_capture,
        snapshot_restore: extras.snapshot_restore.take(),
    })
    .await?;

    teardown_guest_run(
        TeardownArgs {
            outcome,
            pages,
            display_outer_guard,
            mem_table,
            ram,
            restore_snap_keep,
            control_lease,
            venus_lease,
            sparse_vm_id,
            use_demand_ram,
            use_sparse_ram,
            ram_size,
            arena_bytes_during: ram_size,
            fork_us,
        },
        move || {
            iommu_guard.map(|guard| {
                let summary = guard
                    .release_with_reset(TeardownReset::FlrSupportedFuncs)
                    .summary;
                log_iommu_teardown(&summary);
                summary
            })
        },
        inspect_hook,
    )
}
