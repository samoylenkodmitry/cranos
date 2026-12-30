use alloc::string::String;
use alloc::sync::Arc;

use cranos_runtime::bar1_console::{Bar1ConsoleOverlap, classify_bar1_console_overlap};
use cranos_runtime::frame_pool::SparseVmId;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::{DEMAND_INIT_MAPPED_BYTES, GuestRamLayout};
use cranos_runtime::iommu_domain::IsolationSummary;

use crate::npt::NptTable;
use crate::pci_passthrough::GpuPassthroughRuntime;
use crate::svm::hw::{DisplayBar1InnerGuard, DisplayBar1OuterGuard, GuestRamBacking};
use crate::svm::vm_exec::PciPassthroughMode;

use super::super::ram_setup::build_dynamic_npt;
use super::super::scrub::scrub_contiguous_ram;

pub(super) fn initial_scrub_bytes(
    use_demand_ram: bool,
    ram_layout: GuestRamLayout,
    ram_size: usize,
) -> usize {
    if use_demand_ram {
        (DEMAND_INIT_MAPPED_BYTES as u64).min(ram_layout.low_bytes()) as usize
    } else {
        ram_size
    }
}

pub(super) async fn scrub_guest_ram(
    ram: &GuestRamBacking,
    scrub_bytes: usize,
    cooperative: bool,
    gpu_service_ctrl: bool,
) -> (usize, bool) {
    if let Some((phys_base, _)) = ram.contiguous_lease() {
        scrub_contiguous_ram(phys_base, scrub_bytes, cooperative, gpu_service_ctrl).await
    } else {
        (1, false)
    }
}

pub(super) fn build_guest_npt(
    restored_npt: Option<NptTable>,
    sparse_vm_id: Option<SparseVmId>,
    ram: &GuestRamBacking,
    ram_layout: GuestRamLayout,
    scrub_bytes: usize,
    use_demand_ram: bool,
    needs_device_npt: bool,
) -> Result<Option<NptTable>, String> {
    let need_dynamic_npt = use_demand_ram || needs_device_npt || ram_layout.has_high_ram();
    build_dynamic_npt(
        restored_npt,
        sparse_vm_id,
        ram,
        ram.size_bytes(),
        scrub_bytes,
        use_demand_ram,
        need_dynamic_npt,
    )
}

pub(super) fn build_mem_table(
    dynamic_npt: Option<&NptTable>,
    ram: &GuestRamBacking,
    ram_size: usize,
) -> Arc<GuestMemTable> {
    if let Some(npt) = dynamic_npt {
        npt.mem_table()
    } else {
        let (phys_base, _) = ram.contiguous_lease().expect("contiguous guest RAM");
        Arc::new(GuestMemTable::linear(phys_base, ram_size))
    }
}

pub(super) fn validate_guest_image_bounds(
    is_snapshot_restore: bool,
    load_gpa: u64,
    image_len: usize,
    ram_layout: GuestRamLayout,
) -> Result<(), String> {
    if !is_snapshot_restore
        && (load_gpa < 0x8000 || load_gpa.saturating_add(image_len as u64) > ram_layout.low_bytes())
    {
        return Err(String::from(
            "64-bit guest image out of disposable RAM bounds",
        ));
    }
    Ok(())
}

pub(super) fn acquire_display_outer_guard(
    pci_passthrough: Option<&PciPassthroughMode<'_>>,
    gpu_service_ctrl: bool,
) -> Result<Option<DisplayBar1OuterGuard>, String> {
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
    match bare_metal_func0 {
        Some(func0) => DisplayBar1OuterGuard::acquire_if_overlapping(func0, gpu_service_ctrl),
        None => Ok(None),
    }
}

pub(super) fn reconcile_bar1_console_overlap(
    pci_rt: Option<&GpuPassthroughRuntime>,
    display_outer_guard: &mut Option<DisplayBar1OuterGuard>,
) -> (Option<Bar1ConsoleOverlap>, Option<DisplayBar1InnerGuard>) {
    let mut exact_bar1_overlap = None;
    if let (Some(console), Some((_, host_bar1_base, bar1_size))) = (
        crate::fb::console_geometry(),
        pci_rt.and_then(GpuPassthroughRuntime::primary_bar1_spec),
    ) {
        let overlap = classify_bar1_console_overlap(console, host_bar1_base, bar1_size);
        if overlap == Bar1ConsoleOverlap::Disjoint {
            if let Some(outer) = display_outer_guard.take() {
                outer.release_disjoint();
            }
        } else if let Some(outer) = display_outer_guard.as_mut() {
            outer.expected_bar1_base = host_bar1_base;
        }
        exact_bar1_overlap = Some(overlap);
    }
    let display_inner_guard = display_outer_guard
        .as_ref()
        .map(|outer| DisplayBar1InnerGuard {
            generation: outer.generation,
        });
    (exact_bar1_overlap, display_inner_guard)
}

pub(super) fn log_ram_scrub_timing(
    is_snapshot_restore: bool,
    initial_scrub_bytes: usize,
    ram_size: usize,
    use_sparse_ram: bool,
    scrub_workers: usize,
    used_async_ap_scrub: bool,
    scrub_start_ns: u64,
) {
    let scrub_ms = crate::cpu::now_nanos().saturating_sub(scrub_start_ns) / 1_000_000;
    if !is_snapshot_restore && ram_size >= (256 << 20) {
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
}

pub(super) fn log_iommu_teardown(summary: &IsolationSummary) {
    crate::kprintln!(
        "[iommu] teardown flr_ok={} cmd_restored={} evts={} first_evt={:?} ram={:?}",
        summary.flr_ok,
        summary.cmd_restored,
        summary.evt_count,
        summary.first_evt,
        summary.ram_disposition,
    );
}
