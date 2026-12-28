use alloc::string::String;
use alloc::vec::Vec;

use cranos_boot_info::{BootInfo, MemoryRegion};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::format_warm_handoff_error_string;
use cranos_runtime::warm_handoff::{
    DEFAULT_MIN_DEST_PHYS, HandoffConstraints, PAGE_SIZE, PhysRange, WarmHandoffPlan,
    WarmHandoffScratch, plan_warm_handoff_into, reserve_regions_in_memory_map_into,
};
use cranos_runtime::xapian_hwid_hotpath::{WarmHandoffDryRunView, write_warm_handoff_dry_run_json};

use super::page_tables::{LowPagePool, PageBlock, build_handoff_page_tables};
use super::snapshot::MAX_BOOT_REGIONS;

pub(super) struct LivePlanInputs<'a> {
    pub(super) elf_bytes: &'a [u8],
    pub(super) expected_sha256: [u8; 32],
    pub(super) base_map: &'a [MemoryRegion],
    pub(super) fb_range: Option<PhysRange>,
    pub(super) acpi_rsdp_addr: u64,
    pub(super) trampoline_phys: u64,
    pub(super) boot_info_phys: u64,
    pub(super) regions_phys: u64,
    pub(super) regions_pages: usize,
    pub(super) boot_entries_phys: u64,
    pub(super) pt_pool_phys: u64,
    pub(super) pt_pool_bytes: u64,
    pub(super) dest_kernel_phys: u64,
    pub(super) stack_phys: u64,
    pub(super) stack_size: u64,
    pub(super) meta_pt_bytes: usize,
    pub(super) max_phys: u64,
    pub(super) has_1gib: bool,
}

pub(super) fn plan_dry_run_sync(
    elf_bytes: &[u8],
    expected_sha256: [u8; 32],
    target_label: &'static str,
    base_map: &[MemoryRegion],
    bi_snap: &BootInfo,
    fb_range: Option<PhysRange>,
) -> Result<String, (&'static str, String)> {
    let tmp_tramp = PageBlock::alloc_zeroed(PAGE_SIZE as usize)
        .map_err(|e| ("500 Internal Server Error", e))?;
    let tmp_bi = PageBlock::alloc_zeroed(PAGE_SIZE as usize)
        .map_err(|e| ("500 Internal Server Error", e))?;
    let mut constraints = HandoffConstraints::new(
        base_map,
        PhysRange::new(tmp_tramp.phys_addr(), PAGE_SIZE),
        PhysRange::new(tmp_bi.phys_addr(), PAGE_SIZE),
        elf_bytes.as_ptr() as u64,
    );
    constraints.framebuffer = fb_range;
    constraints.acpi_rsdp_phys = bi_snap.acpi_rsdp_addr;
    constraints.min_dest_phys = DEFAULT_MIN_DEST_PHYS;

    let mut scratch = WarmHandoffScratch::new();
    let mut plan = WarmHandoffPlan::empty();
    plan_warm_handoff_into(
        elf_bytes,
        expected_sha256,
        &constraints,
        &mut scratch,
        &mut plan,
    )
    .map_err(|e| {
        (
            "422 Unprocessable Entity",
            format_warm_handoff_error_string(&e),
        )
    })?;

    let mut resp = String::with_capacity(320);
    write_warm_handoff_dry_run_json(
        &mut resp,
        &WarmHandoffDryRunView {
            target_slot: target_label,
            sha256: &plan.sha256,
            entry_virt: plan.entry_virt,
            virt_base: plan.virt_base,
            dest_phys_base: plan.dest_phys_base,
            image_size: plan.image_size,
            segments: plan.segments.len(),
            copy_ops: plan.copy_ops.len(),
            zero_ops: plan.zero_ops.len(),
            bss_bytes: plan.total_bss_bytes(),
        },
    );
    Ok(resp)
}

pub(super) fn prepare_live_plan_and_pt_sync(
    inp: &LivePlanInputs<'_>,
    plan: &mut WarmHandoffPlan,
    updated_map: &mut Vec<MemoryRegion>,
) -> Result<u64, (&'static str, String)> {
    let reserved_ranges = [
        PhysRange::new(inp.regions_phys, (inp.regions_pages as u64) * PAGE_SIZE),
        PhysRange::new(inp.boot_entries_phys, PAGE_SIZE),
        PhysRange::new(inp.pt_pool_phys, inp.pt_pool_bytes),
        PhysRange::new(inp.stack_phys, inp.stack_size),
    ];
    let mut constraints = HandoffConstraints::new(
        inp.base_map,
        PhysRange::new(inp.trampoline_phys, PAGE_SIZE),
        PhysRange::new(inp.boot_info_phys, PAGE_SIZE),
        inp.elf_bytes.as_ptr() as u64,
    );
    constraints.framebuffer = inp.fb_range;
    constraints.acpi_rsdp_phys = inp.acpi_rsdp_addr;
    constraints.reserved_ranges = &reserved_ranges;
    constraints.target_phys_base = Some(inp.dest_kernel_phys);
    constraints.min_dest_phys = DEFAULT_MIN_DEST_PHYS;

    let mut scratch = WarmHandoffScratch::new();
    plan_warm_handoff_into(
        inp.elf_bytes,
        inp.expected_sha256,
        &constraints,
        &mut scratch,
        plan,
    )
    .map_err(|e| {
        (
            "422 Unprocessable Entity",
            format_warm_handoff_error_string(&e),
        )
    })?;

    let claimed_kernel_ranges = [
        PhysRange::new(plan.dest_phys_base, plan.image_size),
        PhysRange::new(inp.stack_phys, inp.stack_size),
        PhysRange::new(inp.boot_info_phys, inp.meta_pt_bytes as u64),
    ];
    reserve_regions_in_memory_map_into(
        inp.base_map,
        &claimed_kernel_ranges,
        MAX_BOOT_REGIONS,
        &mut scratch,
        updated_map,
    )
    .map_err(|e| {
        (
            "422 Unprocessable Entity",
            format_warm_handoff_error_string(&e),
        )
    })?;

    let mut pt_pool = LowPagePool::new(inp.pt_pool_phys, inp.pt_pool_bytes);
    build_handoff_page_tables(
        &mut pt_pool,
        plan,
        inp.stack_phys,
        inp.max_phys,
        inp.has_1gib,
    )
    .map_err(|e| ("500 Internal Server Error", e))
}
