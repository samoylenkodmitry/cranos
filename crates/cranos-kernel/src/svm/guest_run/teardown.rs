use alloc::string::String;
use alloc::sync::Arc;
use core::sync::atomic::Ordering;

use crate::gpu_bridge::VenusClientLease;
use crate::mem;
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::format_mib_opt_stack;

use super::super::hw::{
    ControlPagesLease, DisplayBar1OuterGuard, GuestRamBacking, GuestRunResult, LAST_EXIT_CODE,
    LAST_GUEST_RAX, PROBE_RUNS, SvmProbePages, wr_u8,
};
use super::super::hypercalls::{SHARED_FB_GPA, VMCB_TLB_CONTROL};
use super::smp_exec::GuestExecOutcome;

pub(super) struct TeardownArgs<'a> {
    pub(super) outcome: GuestExecOutcome<'a>,
    pub(super) pages: &'static SvmProbePages,
    pub(super) display_outer_guard: Option<DisplayBar1OuterGuard>,
    pub(super) mem_table: Arc<GuestMemTable>,
    pub(super) ram: GuestRamBacking,
    pub(super) restore_snap_keep: Option<Arc<crate::vm_snapshot_host::LiveVmSnapshot>>,
    pub(super) control_lease: ControlPagesLease,
    pub(super) venus_lease: Option<VenusClientLease>,
    pub(super) sparse_vm_id: Option<SparseVmId>,
    pub(super) use_demand_ram: bool,
    pub(super) use_sparse_ram: bool,
    pub(super) ram_size: usize,
    pub(super) arena_bytes_during: usize,
    pub(super) fork_us: u64,
}

pub(super) fn teardown_guest_run(
    mut args: TeardownArgs<'_>,
    release_iommu: impl FnOnce() -> Option<cranos_runtime::iommu_domain::IsolationSummary>,
    inspect_hook: impl FnOnce(&GuestMemTable),
) -> Result<GuestRunResult, String> {
    let GuestExecOutcome {
        mut display_inner_guard,
        mut pci_rt,
        mut dynamic_npt,
        mmio_bus,
        timed_out,
        shutdown,
        exhausted,
        exit_code,
        exit_info1,
        exit_info2,
        guest_rax,
        guest_rip,
        guest_cr2,
        guest_cr3,
        guest_cr4,
        total_exits,
        io_exits,
        msr_exits,
        cpuid_exits,
        pause_exits,
        intr_exits,
        mmio_exits,
        window_presents,
        window_rejected,
        window_w,
        window_h,
        window_rgba,
        guest_r8,
        guest_r9,
        guest_r10,
        guest_r11,
        guest_r12,
        serial_out,
        captured_snapshot_us,
    } = args.outcome;

    // Re-suspend host BAR1 writes before PCI teardown and FLR.
    drop(display_inner_guard.take());
    let (pci_npt_syncs, pci_msix_traps, pci_msix_vector0) =
        if let (Some(pci), Some(npt)) = (pci_rt.as_mut(), dynamic_npt.as_mut()) {
            let stats = (
                pci.npt_sync_count(),
                pci.msix_trap_exits(),
                pci.msix_route(0, 0)
                    .filter(|r| r.enabled && !r.masked)
                    .map(|r| r.vector),
            );
            pci.teardown(npt, || unsafe {
                wr_u8(args.pages.vmcb_pa, VMCB_TLB_CONTROL, 1)
            });
            stats
        } else {
            (0, 0, None)
        };
    if let (Some(lease), Some(npt)) = (args.venus_lease.as_mut(), dynamic_npt.as_mut()) {
        lease.detach_with_npt(npt, || unsafe {
            wr_u8(args.pages.vmcb_pa, VMCB_TLB_CONTROL, 1)
        });
    }
    drop(pci_rt.take());
    let (cow_faults, demand_faults) = dynamic_npt.as_ref().map_or((0u64, 0u64), |npt| {
        (npt.cow_fault_count(), npt.demand_fault_count())
    });
    if let Some(ref snap) = args.restore_snap_keep {
        snap.record_cow_faults(cow_faults);
    }
    if args.use_demand_ram
        && let Some(ref npt) = dynamic_npt
    {
        let faults = npt.demand_fault_count();
        let reclaimed = mmio_bus.balloon_reclaimed_2m_chunks();
        if faults > 0 || reclaimed > 0 {
            let own = args.sparse_vm_id.map(mem::guest_frames).unwrap_or_default();
            // The measured values for the start and for the reserve of a guest come from this line.
            let picture = format_mib_opt_stack(own.at_picture.map(|frames| frames << 21));
            let growth = format_mib_opt_stack(own.growth_bytes());
            crate::kprintln!(
                "[guest-ram] sparse={} demand_faults={} faulted={}MiB cow_faults={} balloon_reclaimed={}MiB total={}MiB most={}MiB at_picture={} growth_after_picture={}",
                args.use_sparse_ram,
                faults,
                faults * 2,
                cow_faults,
                reclaimed * 2,
                args.ram_size >> 20,
                own.most * 2,
                picture.as_str(),
                growth.as_str(),
            );
        }
    }
    drop(dynamic_npt.take());
    let iommu_summary = release_iommu();
    if let Some(outer) = args.display_outer_guard {
        let flr_ok = iommu_summary
            .as_ref()
            .is_none_or(|s| s.flr_ok && s.cmd_restored);
        outer.finish(flr_ok);
    }
    let contiguous_lease = args.ram.contiguous_lease().map(|(_, l)| l);
    // A failed drain can leave DMA active. Do not inspect even the first
    // pixel until the domain has returned this exact lease to CPU ownership.
    if let Some(lease) = contiguous_lease
        && !mem::vm_arena_accessible(lease)
    {
        return Err("guest RAM quarantined after DMA teardown".into());
    }
    let mut shared_px = [0u8; 4];
    unsafe {
        let _ = args.mem_table.read_bytes(SHARED_FB_GPA, &mut shared_px);
    }
    inspect_hook(&args.mem_table);
    drop(args.mem_table);
    drop(args.ram);
    drop(args.restore_snap_keep);
    drop(args.control_lease);
    if let Some(lease) = contiguous_lease
        && mem::vm_arena_reserved(lease)
    {
        return Err("guest RAM lease still reserved".into());
    }
    if mmio_bus.volume_failed() {
        return Err("Linux home write failed".into());
    }
    let (virtio_blk_reads, virtio_blk_writes_rejected, virtio_notifies) =
        mmio_bus.virtio_counters();

    PROBE_RUNS.fetch_add(1, Ordering::Relaxed);
    LAST_EXIT_CODE.store(exit_code, Ordering::Relaxed);
    LAST_GUEST_RAX.store(guest_rax, Ordering::Relaxed);

    Ok(GuestRunResult {
        shutdown,
        exhausted,
        exit_code,
        exit_info1,
        exit_info2,
        guest_rax,
        guest_rip,
        guest_cr2,
        guest_cr3,
        guest_cr4,
        total_exits,
        io_exits,
        msr_exits,
        cpuid_exits,
        pause_exits,
        intr_exits,
        mmio_exits,
        pci_npt_syncs,
        pci_msix_traps,
        pci_msix_vector0,
        iommu_summary,
        virtio_status: mmio_bus.virtio_status(),
        virtio_console_out: mmio_bus.console_out().to_vec(),
        virtio_blk_reads,
        virtio_blk_writes_rejected,
        virtio_notifies,
        window_presents,
        window_rejected,
        window_w,
        window_h,
        window_rgba,
        guest_r8,
        guest_r9,
        guest_r10,
        guest_r11,
        guest_r12,
        serial_out,
        shared_px,
        arena_bytes_during: args.arena_bytes_during,
        timed_out,
        cow_faults,
        demand_faults,
        fork_us: args.fork_us,
        captured_snapshot_us,
    })
}
