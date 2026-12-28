use alloc::string::String;
use alloc::vec::Vec;

use cranos_boot_info::board_key::BoardKey;
use cranos_boot_info::slots::{BootInfoV2, FirmwareExit, FirmwareRandom, LoaderTiming};
use cranos_boot_info::{BOOT_INFO_MAGIC, KERNEL_STACK_PAGES, MemoryRegion};
use cranos_runtime::kernel_boot_s3_search_hotpath::{StackSha256Hex, plan_handoff_meta_pt_layout};
use cranos_runtime::kernel_desk_winhost_llmsess_hotpath::{
    effective_trial_watchdog_secs, format_warm_handoff_error_string, usable_ram_bytes_and_max_phys,
};
use cranos_runtime::warm_handoff::{PAGE_SIZE, PhysRange, WarmHandoffPlan, validate_elf_image};
use cranos_runtime::xapian_hwid_hotpath::{
    WarmHandoffArmedView, write_warm_handoff_armed_json, write_warm_handoff_error_json,
};

use crate::boot_slots::{self, WarmTarget};
use crate::net::HttpClient;
use crate::{mem, pal};

use super::execute::{PreparedWarmHandoff, arm_prepared};
use super::page_tables::{PageBlock, cpu_supports_1gib_pages};
use super::plan::{LivePlanInputs, plan_dry_run_sync, prepare_live_plan_and_pt_sync};
use super::snapshot::{
    MAX_BOOT_REGIONS, check_runtime_preconditions, copy_outgoing_tables, entry_pci,
    read_snapshot_for_plan,
};
use super::trampoline::{alloc_or_reuse_trampoline_page, install_trampoline};

const HANDOFF_FLUSH_DELAY_NS: u64 = 200_000_000;

/// Parsed HTTP parameters for `POST /boot/warm-reboot`.
#[derive(Clone, Debug)]
pub struct WarmRebootRequest {
    pub target: WarmTarget,
    pub expected_sha256: Option<[u8; 32]>,
    pub dry_run: bool,
    pub consume_try: bool,
}

/// Enqueues an asynchronous `POST /boot/warm-reboot` request on the serialized `boot_slots` worker.
pub fn start_http(client: HttpClient, req: WarmRebootRequest) {
    boot_slots::enqueue_async(async move {
        match handle_warm_reboot_later(req).await {
            Ok(body) => client.answer(&body),
            Err((status, err)) => {
                let mut body = String::with_capacity(28 + err.len());
                write_warm_handoff_error_json(&mut body, &err);
                client.answer_status(status, &body);
            }
        }
    });
}

async fn handle_warm_reboot_later(
    req: WarmRebootRequest,
) -> Result<String, (&'static str, String)> {
    check_runtime_preconditions()?;

    let selection = boot_slots::load_warm_handoff_target_later(
        req.target,
        req.expected_sha256,
        req.consume_try,
    )
    .await
    .map_err(|e| ("422 Unprocessable Entity", e))?;

    // Pure preflight ELF + SHA-256 verification before touching any physical page allocation.
    let summary =
        validate_elf_image(&selection.elf_bytes, selection.expected_sha256).map_err(|e| {
            (
                "422 Unprocessable Entity",
                format_warm_handoff_error_string(&e),
            )
        })?;

    let (base_map, bi_snap, esp_guid, hibernate_location) = read_snapshot_for_plan();

    let fb_range = (bi_snap.fb.phys_addr != 0 && bi_snap.fb.size != 0)
        .then(|| PhysRange::new(bi_snap.fb.phys_addr, bi_snap.fb.size));

    if req.dry_run {
        return plan_dry_run_sync(
            &selection.elf_bytes,
            selection.expected_sha256,
            selection.target_label,
            &base_map,
            &bi_snap,
            fb_range,
        );
    }

    // Live warm handoff preparation: allocate destination image + stack (RAII) and <4 GiB metadata/PTs.
    let dest_kernel_buf = PageBlock::alloc_zeroed(summary.image_size as usize)
        .map_err(|e| ("500 Internal Server Error", e))?;
    let stack_buf = PageBlock::alloc_zeroed((KERNEL_STACK_PAGES * PAGE_SIZE) as usize)
        .map_err(|e| ("500 Internal Server Error", e))?;
    let trampoline_phys =
        alloc_or_reuse_trampoline_page().map_err(|e| ("500 Internal Server Error", e))?;

    let has_1gib = cpu_supports_1gib_pages();
    let (_, base_max_phys) =
        usable_ram_bytes_and_max_phys(&base_map, bi_snap.fb.phys_addr, bi_snap.fb.size);
    let max_phys = base_max_phys
        .max(
            dest_kernel_buf
                .phys_addr()
                .saturating_add(dest_kernel_buf.size()),
        )
        .max(stack_buf.phys_addr().saturating_add(stack_buf.size()));

    // Layout inside contiguous `< 4 GiB` block:
    //   [0]: BootInfoV2 (1 page)
    //   [1..1+regions_pages]: MemoryRegion array (6 pages)
    //   [1+regions_pages]: UefiBootEntry array (1 page)
    //   [rest]: PML4 + PDPT + PD + PT pages
    let pt_layout = plan_handoff_meta_pt_layout(
        max_phys,
        summary.image_size,
        MAX_BOOT_REGIONS,
        core::mem::size_of::<MemoryRegion>(),
        has_1gib,
    )
    .ok_or_else(|| {
        (
            "500 Internal Server Error",
            String::from("warm-handoff page-table layout size overflow"),
        )
    })?;
    let regions_pages = pt_layout.regions_pages;
    let pt_pages = pt_layout.pt_pages;
    let meta_pt_bytes = pt_layout.total_bytes;
    let meta_pt_phys =
        mem::alloc_dma_zeroed(meta_pt_bytes, PAGE_SIZE as usize).ok_or_else(|| {
            (
                "500 Internal Server Error",
                String::from(
                    "failed to allocate <4 GiB BootInfo/page-table block for warm handoff",
                ),
            )
        })?;
    if meta_pt_phys + meta_pt_bytes as u64 > 0x1_0000_0000 {
        return Err((
            "500 Internal Server Error",
            String::from("warm-handoff page tables fell above 4 GiB (unsafe for 32-bit AP SIPI)"),
        ));
    }

    let boot_info_phys = meta_pt_phys;
    let regions_phys = boot_info_phys + PAGE_SIZE;
    let boot_entries_phys = regions_phys + (regions_pages as u64) * PAGE_SIZE;
    let pt_pool_phys = boot_entries_phys + PAGE_SIZE;
    let pt_pool_bytes = (pt_pages as u64) * PAGE_SIZE;

    let mut plan = WarmHandoffPlan::empty();
    let mut updated_map = Vec::with_capacity(base_map.len().saturating_add(8));
    let new_cr3 = prepare_live_plan_and_pt_sync(
        &LivePlanInputs {
            elf_bytes: &selection.elf_bytes,
            expected_sha256: selection.expected_sha256,
            base_map: &base_map,
            fb_range,
            acpi_rsdp_addr: bi_snap.acpi_rsdp_addr,
            trampoline_phys,
            boot_info_phys,
            regions_phys,
            regions_pages,
            boot_entries_phys,
            pt_pool_phys,
            pt_pool_bytes,
            dest_kernel_phys: dest_kernel_buf.phys_addr(),
            stack_phys: stack_buf.phys_addr(),
            stack_size: stack_buf.size(),
            meta_pt_bytes,
            max_phys,
            has_1gib,
        },
        &mut plan,
        &mut updated_map,
    )?;

    // Commit durable Slot B trial debit ONLY after ELF, memory map, and page tables are ready.
    let final_update = match selection.pending_trial_debit {
        Some(debit) => boot_slots::commit_trial_debit_later(debit)
            .await
            .map_err(|e| ("422 Unprocessable Entity", e))?,
        None => selection.update,
    };

    let trial_watchdog_secs = effective_trial_watchdog_secs(
        bi_snap.trial_watchdog_tagged,
        final_update.trial_boot,
        cranos_boot_info::watchdog::DEFAULT_TRIAL_WATCHDOG_SECS,
    );
    let effective_watchdog_secs = cranos_boot_info::watchdog::WatchdogPolicy::new(
        bi_snap.watchdog_secs,
        trial_watchdog_secs,
        final_update.trial_boot != 0,
    )
    .effective_secs();

    let mut fresh_rng = [0u8; 64];
    let rng_ok = pal::fill_random(&mut fresh_rng).is_ok();

    // Populate outgoing MemoryRegion and UefiBootEntry tables in `< 4 GiB` handoff memory
    // without cloning `boot_entries` onto the heap.
    let (boot_entries_len, snap_random) =
        copy_outgoing_tables(regions_phys, boot_entries_phys, &updated_map);
    let firmware_random = if rng_ok {
        FirmwareRandom::new(fresh_rng)
    } else {
        snap_random
    };

    let mut next_bi = bi_snap;
    next_bi.magic = BOOT_INFO_MAGIC;
    next_bi.memory_map_ptr = regions_phys;
    next_bi.memory_map_len = updated_map.len() as u64;
    next_bi.kernel_phys_base = plan.dest_phys_base;
    next_bi.kernel_size = plan.image_size;
    next_bi.pml4_phys_addr = new_cr3;
    next_bi.has_1gib_pages = u8::from(has_1gib);
    next_bi.active_slot = selection.active_slot;
    next_bi.trial_watchdog_tagged =
        cranos_boot_info::watchdog::encode_trial_watchdog_word(trial_watchdog_secs);
    if boot_entries_len > 0 {
        next_bi.boot_entries_ptr = boot_entries_phys;
        next_bi.boot_entries_len = boot_entries_len;
    }

    unsafe {
        (boot_info_phys as *mut BootInfoV2).write(BootInfoV2 {
            prefix: next_bi,
            update: final_update,
            esp_guid,
            hibernate_location,
            firmware_random,
            board_key: BoardKey::NONE,
            loader_timing: LoaderTiming::NONE,
            firmware_exit: FirmwareExit::NONE,
        });
    }

    // Install trampoline machine code + TrampolineArgs onto the identity-mapped trampoline page.
    let (pci_tag, pci_roots) = entry_pci();
    let args_phys = install_trampoline(
        trampoline_phys,
        new_cr3,
        boot_info_phys,
        pci_tag,
        pci_roots,
        &plan,
    )?;

    let sha256_hex = StackSha256Hex::from_digest(&plan.sha256);
    let mut resp = String::with_capacity(320);
    write_warm_handoff_armed_json(
        &mut resp,
        &WarmHandoffArmedView {
            target_slot: selection.target_label,
            sha256_hex: sha256_hex.as_str(),
            entry_virt: plan.entry_virt,
            dest_phys_base: plan.dest_phys_base,
            image_size: plan.image_size,
            copy_ops: plan.copy_ops.len(),
            zero_ops: plan.zero_ops.len(),
            bss_bytes: plan.total_bss_bytes(),
            handoff_delay_ms: HANDOFF_FLUSH_DELAY_NS / 1_000_000,
        },
    );

    let prepared = PreparedWarmHandoff {
        _source_elf: selection.elf_bytes,
        _dest_kernel_buf: dest_kernel_buf,
        _stack_buf: stack_buf,
        trampoline_phys,
        args_phys,
        boot_info_phys,
        new_cr3,
        entry_virt: plan.entry_virt,
        effective_watchdog_secs,
        target_label: selection.target_label,
        copy_ops_count: plan.copy_ops.len(),
        zero_ops_count: plan.zero_ops.len(),
        sha256_hex,
    };

    arm_prepared(prepared, HANDOFF_FLUSH_DELAY_NS);
    Ok(resp)
}
