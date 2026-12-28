use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::mem;
use crate::storage_bridge::Service;
use cranos_runtime::guest::Window;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::GuestRamLayout;

use super::super::hw::{
    DisplayBar1InnerGuard, DisplayBar1OuterGuard, GuestRunResult, require_svm_caps,
};
use super::super::vm_exec::{GuestLaunch, PciPassthroughMode};
use super::mmio_setup::{MmioSetupArgs, PreparedMmio, configure_mmio_bus};
use super::ram_setup::{
    AcquiredGuestRam, acquire_guest_ram, attach_pci_runtime, build_dynamic_npt,
};
use super::scrub::scrub_contiguous_ram;
use super::single_vcpu::{SingleVcpuArgs, run_single_vcpu};
use super::smp_exec::{SmpExecArgs, run_smp_vcpus};
use super::teardown::{TeardownArgs, teardown_guest_run};
use super::vmcb_init::{VmcbInitArgs, init_vmcb_and_guest_memory};

pub(in crate::svm) unsafe fn run_guest_64_ex(
    launch: GuestLaunch<'_>,
    setup_hook: impl FnOnce(u64, usize),
    inspect_hook: impl FnOnce(u64, usize),
) -> Result<GuestRunResult, String> {
    // Only workspace jobs can suspend. Keep one implementation of the exit
    // loop for the direct-boot, probe and workspace paths.
    cranos_runtime::drive(
        async {
            unsafe { run_guest_sliced(launch, setup_hook, inspect_hook, false, None) }
                .await
                .map(alloc::boxed::Box::new)
        },
        || Ok(()),
    )
    .map(|r| *r)
}

#[derive(Default)]
pub(in crate::svm) struct RunGuestExtras {
    pub(in crate::svm) asked_ns: u64,
    pub(in crate::svm) demand_premap: Option<(u64, usize)>,
    pub(in crate::svm) storage_service: Option<(
        &'static Service,
        Vec<cranos_runtime::storage_service::LeasedPartitionSlot>,
    )>,
    pub(in crate::svm) snapshot_capture: Option<String>,
    pub(in crate::svm) smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    pub(in crate::svm) snapshot_restore: Option<(
        Arc<crate::vm_snapshot_host::LiveVmSnapshot>,
        cranos_runtime::vm_snapshot::SnapshotCookie,
    )>,
    pub(in crate::svm) builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    pub(in crate::svm) builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
}

pub(in crate::svm) async unsafe fn run_guest_sliced(
    launch: GuestLaunch<'_>,
    setup_hook: impl FnOnce(u64, usize),
    inspect_hook: impl FnOnce(u64, usize),
    cooperative: bool,
    window: Option<Window>,
) -> Result<GuestRunResult, String> {
    unsafe {
        run_guest_sliced_ex(
            launch,
            |mem| {
                setup_hook(
                    mem.linear_base().expect("contiguous guest RAM"),
                    mem.ram_bytes(),
                )
            },
            |mem| {
                inspect_hook(
                    mem.linear_base().expect("contiguous guest RAM"),
                    mem.ram_bytes(),
                )
            },
            cooperative,
            window,
            RunGuestExtras::default(),
        )
        .await
    }
}

pub(in crate::svm) async unsafe fn run_guest_sliced_ex(
    launch: GuestLaunch<'_>,
    setup_hook: impl FnOnce(&GuestMemTable),
    inspect_hook: impl FnOnce(&GuestMemTable),
    cooperative: bool,
    window: Option<Window>,
    extras: RunGuestExtras,
) -> Result<GuestRunResult, String> {
    let asked_ns = extras.asked_ns;
    let demand_premap = extras.demand_premap;
    let storage_service = extras.storage_service;
    let snapshot_capture = extras.snapshot_capture;
    let smp_snapshot_capture = extras.smp_snapshot_capture;
    let mut snapshot_restore = extras.snapshot_restore;
    let builder_cache = extras.builder_cache;
    let builder_toolchain = extras.builder_toolchain;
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
    let restore_snap_keep = snapshot_restore.as_ref().map(|(s, _)| Arc::clone(s));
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
        demand_premap.is_some(),
        snapshot_capture.is_some() || smp_snapshot_capture.is_some(),
        snapshot_restore.as_ref().map(|(s, _)| s),
    )?;
    let pages = control_lease.pages;
    let ram_size = ram.size_bytes();
    let ram_layout = GuestRamLayout::new(ram_size);
    let sparse_vm_id = ram.sparse_vm_id();
    let initial_scrub_bytes = if use_demand_ram {
        (cranos_runtime::guest_memory::DEMAND_INIT_MAPPED_BYTES as u64).min(ram_layout.low_bytes())
            as usize
    } else {
        ram_size
    };
    // The arena may have held a different guest or model. For IOMMU passthrough guests, clear
    // every byte upfront before granting device DMA access. For non-IOMMU demand-paged guests,
    // allocate and zero only the first 2 MiB frame upfront from `FramePool`
    // and lazily claim/zero each remaining 2 MiB frame on first VMEXIT_NPF or host DMA write.
    // For CoW snapshot restores, zero bytes are scrubbed (0 ms).
    let scrub_start_ns = crate::cpu::now_nanos();
    let (scrub_workers, used_async_ap_scrub) = if let Some((phys_base, _)) = ram.contiguous_lease()
    {
        scrub_contiguous_ram(
            phys_base,
            initial_scrub_bytes,
            cooperative,
            gpu_service_ctrl,
        )
        .await
    } else {
        (1, false)
    };
    // Outer display guard outlives `iommu_guard` so host BAR1 stays suspended through PCI probe,
    // runtime (unless NVIDIA console preservation is verified), and FLR teardown, then restores
    // only after `iommu_guard` completes FLR without quarantine and physical BAR1 is verified.
    let bare_metal_func0 = match pci_passthrough {
        Some(
            PciPassthroughMode::BareMetal(funcs) | PciPassthroughMode::BareMetalWithReset(funcs),
        ) => funcs
            .iter()
            .copied()
            .find(|f| f.func == 0)
            .or_else(|| funcs.first().copied()),
        _ => None,
    };
    let mut display_outer_guard = match bare_metal_func0 {
        Some(func0) => DisplayBar1OuterGuard::acquire_if_overlapping(func0, gpu_service_ctrl)?,
        None => None,
    };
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
    let need_dynamic_npt = use_demand_ram
        || pci_passthrough.is_some()
        || venus_lease.is_some()
        || local_venus.is_some()
        || ram_layout.has_high_ram();
    let mut dynamic_npt = build_dynamic_npt(
        restored_npt,
        sparse_vm_id,
        &ram,
        ram_size,
        initial_scrub_bytes,
        use_demand_ram,
        need_dynamic_npt,
    )?;
    let scrub_ms = crate::cpu::now_nanos().saturating_sub(scrub_start_ns) / 1_000_000;
    if snapshot_restore.is_none() && ram_size >= (256 << 20) {
        crate::kprintln!(
            "[guest-boot-ms] ram_scrub={}MiB demand_total={}MiB sparse={} workers={} async_ap={} scrub_ms={}",
            initial_scrub_bytes >> 20,
            ram_size >> 20,
            use_sparse_ram,
            if use_sparse_ram { 1 } else { scrub_workers },
            used_async_ap_scrub,
            scrub_ms,
        );
    }
    let mem_table: Arc<GuestMemTable> = if let Some(ref npt) = dynamic_npt {
        npt.mem_table()
    } else {
        let (phys_base, _) = ram.contiguous_lease().expect("contiguous guest RAM");
        Arc::new(GuestMemTable::linear(phys_base, ram_size))
    };
    let mut pci_rt = attach_pci_runtime(
        pci_passthrough,
        dynamic_npt.as_mut(),
        iommu_guard.is_some(),
        ram_size,
    )?;
    let mut exact_bar1_overlap = None;
    if let (Some(console), Some((_, host_bar1_base, bar1_size))) = (
        crate::fb::console_geometry(),
        pci_rt
            .as_ref()
            .and_then(crate::pci_passthrough::GpuPassthroughRuntime::primary_bar1_spec),
    ) {
        let overlap = cranos_runtime::bar1_console::classify_bar1_console_overlap(
            console,
            host_bar1_base,
            bar1_size,
        );
        if overlap == cranos_runtime::bar1_console::Bar1ConsoleOverlap::Disjoint {
            if let Some(outer) = display_outer_guard.take() {
                outer.release_disjoint();
            }
        } else if let Some(ref mut outer) = display_outer_guard {
            outer.expected_bar1_base = host_bar1_base;
        }
        exact_bar1_overlap = Some(overlap);
    }
    let display_inner_guard = display_outer_guard
        .as_ref()
        .map(|outer| DisplayBar1InnerGuard {
            generation: outer.generation,
        });

    let arena_bytes_during = ram_size;
    if snapshot_restore.is_none()
        && (load_gpa < 0x8000
            || load_gpa.saturating_add(image.len() as u64) > ram_layout.low_bytes())
    {
        return Err(String::from(
            "64-bit guest image out of disposable RAM bounds",
        ));
    }

    let mut mmio_bus = crate::svm_mmio::MmioBus::new_with_rw(blk_ro, blk_rw, console_rx);
    let _service_backing_guard = if gpu_service_ctrl {
        mmio_bus.enable_gpu_ctrl();
        let (phys_base, _) = ram
            .contiguous_lease()
            .ok_or_else(|| String::from("GPU service requires contiguous guest RAM"))?;
        let bar1 = pci_rt
            .as_ref()
            .and_then(crate::pci_passthrough::GpuPassthroughRuntime::primary_bar1_mapping);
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
            initial_scrub_bytes,
            sparse_vm_id,
            window,
            dedicated_ap_apic_id: dedicated_ap.as_ref().map(|(apic, _)| *apic),
            smp_slot: smp_vcpus.as_ref().map(|(res, _)| res.slot()),
            smp_first_apic: smp_vcpus.as_ref().and_then(|(res, _)| res.first_apic_id()),
            smp_snapshot_capture: smp_snapshot_capture.as_ref(),
            snapshot_restore: snapshot_restore.as_ref().map(|(s, _)| s),
            storage_service: storage_service
                .as_ref()
                .map(|(service, slots)| (*service, slots.as_slice())),
            builder_cache,
            builder_toolchain,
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
            demand_premap,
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
                .and_then(crate::pci_passthrough::GpuPassthroughRuntime::primary_bar1_spec),
        },
        &mem_table,
        &mut dynamic_npt,
        &mut mmio_bus,
        snapshot_restore.as_ref(),
        setup_hook,
    )?;

    let outcome = if let Some((reservation, bsp_blk_ro)) = smp_vcpus {
        run_smp_vcpus(SmpExecArgs {
            display_inner_guard,
            pci_rt,
            dynamic_npt,
            mmio_bus,
            reservation,
            bsp_blk_ro,
            pages,
            mem: Arc::clone(&mem_table),
            sparse_vm_id,
            npt_root_pa: vmcb_init.npt_root_pa,
            entry_gpa,
            initial_rsi,
            initial_rsp,
            now_tsc: vmcb_init.now_tsc,
            window,
            surface,
            direct_gpu,
            gpu_service_ctrl,
            storage_service: storage_service.map(|(service, _)| service),
            venus_grant,
            input_events,
            bsp_volume,
            asked_ns,
            snapshot_capture: smp_snapshot_capture,
            snapshot_restore: snapshot_restore.take(),
        })
        .await?
    } else {
        run_single_vcpu(SingleVcpuArgs {
            display_inner_guard,
            pci_rt,
            dynamic_npt,
            mmio_bus,
            local_venus_pump,
            pages,
            mem: Arc::clone(&mem_table),
            sparse_vm_id,
            window,
            surface,
            gpu_service_ctrl,
            direct_gpu,
            venus_grant,
            cooperative,
            linux_gdt,
            input_events,
            max_exits,
            deadline_ns,
            dedicated_ap,
            snapshot_capture,
            smp_snapshot_capture,
            init: vmcb_init,
        })
        .await?
    };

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
            arena_bytes_during,
            fork_us,
        },
        move || {
            iommu_guard.map(|guard| {
                let summary = guard
                    .release_with_reset(
                        cranos_runtime::iommu_domain::TeardownReset::FlrSupportedFuncs,
                    )
                    .summary;
                crate::kprintln!(
                    "[iommu] teardown flr_ok={} cmd_restored={} evts={} first_evt={:?} ram={:?}",
                    summary.flr_ok,
                    summary.cmd_restored,
                    summary.evt_count,
                    summary.first_evt,
                    summary.ram_disposition,
                );
                summary
            })
        },
        inspect_hook,
    )
}
