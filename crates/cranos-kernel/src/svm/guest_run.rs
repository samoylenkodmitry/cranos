use alloc::boxed::Box;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicUsize, Ordering};

use crate::mem;
use crate::storage_bridge::Service;
use cranos_runtime::guest::Budget;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::{
    format_candidate_failure_reason, format_mib_opt_stack,
};

use super::hw::*;
use super::hypercalls::*;
use super::vm_exec::*;
use cranos_runtime::guest::Window;

struct AsyncScrubShared {
    cancel: AtomicBool,
    remaining: AtomicUsize,
}

struct AsyncScrubSlice {
    phys_base: u64,
    len: usize,
    shared: Arc<AsyncScrubShared>,
}

struct AsyncScrubGuard {
    handles: Vec<crate::smp::ApHandle>,
    shared: Arc<AsyncScrubShared>,
    slices: Box<[AsyncScrubSlice]>,
}

impl AsyncScrubGuard {
    fn all_done(&self) -> bool {
        self.shared.remaining.load(Ordering::Acquire) == 0
            && self.handles.iter().all(|&h| crate::smp::is_ap_done(h))
    }
}

impl Drop for AsyncScrubGuard {
    fn drop(&mut self) {
        self.shared.cancel.store(true, Ordering::Release);
        for handle in self.handles.drain(..) {
            crate::smp::release_dedicated_ap_handle(handle);
        }
    }
}

extern "C" fn async_scrub_ap_entry(ctx: *mut ()) {
    let slice = unsafe { &*(ctx as *const AsyncScrubSlice) };
    let chunk = cranos_runtime::guest_memory::ASYNC_AP_SCRUB_CHUNK_BYTES;
    let mut off = 0usize;
    while off < slice.len {
        if slice.shared.cancel.load(Ordering::Relaxed) {
            break;
        }
        let n = chunk.min(slice.len - off);
        unsafe {
            crate::mem::zero_bytes_fast((slice.phys_base + off as u64) as *mut u8, n);
        }
        off += n;
    }
    if slice.shared.remaining.fetch_sub(1, Ordering::AcqRel) == 1 {
        crate::smp::wake_bsp();
    }
}

async fn scrub_contiguous_ram_on_dedicated_aps(
    phys_base: u64,
    total_bytes: usize,
    target_aps: usize,
) -> Option<usize> {
    let mut handles = Vec::with_capacity(target_aps);
    for _ in 0..target_aps {
        if let Some(h) = crate::smp::alloc_dedicated_ap() {
            handles.push(h);
        } else {
            break;
        }
    }
    if handles.len() < 2 {
        for h in handles {
            crate::smp::cancel_unstarted_ap(h);
        }
        return None;
    }
    let worker_count = handles.len();
    let shared = Arc::new(AsyncScrubShared {
        cancel: AtomicBool::new(false),
        remaining: AtomicUsize::new(worker_count),
    });
    let mut slices_vec = Vec::with_capacity(worker_count);
    for worker in 0..worker_count {
        let range =
            cranos_runtime::guest_memory::scrub_worker_slice(total_bytes, worker, worker_count);
        slices_vec.push(AsyncScrubSlice {
            phys_base: phys_base + range.start as u64,
            len: range.len(),
            shared: Arc::clone(&shared),
        });
    }
    let guard = AsyncScrubGuard {
        handles,
        shared,
        slices: slices_vec.into_boxed_slice(),
    };
    {
        let mut launch = Vec::with_capacity(worker_count);
        for (idx, &handle) in guard.handles.iter().enumerate() {
            let ptr = (&guard.slices[idx] as *const AsyncScrubSlice) as *mut ();
            launch.push((handle, async_scrub_ap_entry as extern "C" fn(*mut ()), ptr));
        }
        unsafe {
            crate::smp::start_dedicated_aps(&launch);
        }
    }
    while !guard.all_done() {
        cranos_runtime::checkpoint().await;
    }
    drop(guard);
    Some(worker_count)
}

pub(super) unsafe fn run_guest_64_ex(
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
pub(super) struct RunGuestExtras {
    pub(super) asked_ns: u64,
    pub(super) demand_premap: Option<(u64, usize)>,
    pub(super) storage_service: Option<(
        &'static Service,
        Vec<cranos_runtime::storage_service::LeasedPartitionSlot>,
    )>,
    pub(super) snapshot_capture: Option<String>,
    pub(super) smp_snapshot_capture: Option<crate::svm_smp::SmpSnapshotCaptureCfg>,
    pub(super) snapshot_restore: Option<(
        Arc<crate::vm_snapshot_host::LiveVmSnapshot>,
        cranos_runtime::vm_snapshot::SnapshotCookie,
    )>,
    pub(super) builder_cache: Option<crate::builder_volumes::BuilderScratchDisk>,
    pub(super) builder_toolchain: Option<crate::svm_mmio::GuestDiskFile>,
}

pub(super) async unsafe fn run_guest_sliced(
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

pub(super) async unsafe fn run_guest_sliced_ex(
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
    let mut fork_us = 0u64;
    let (bytes, use_demand_ram, use_sparse_ram, control_lease, ram, mut restored_npt_opt) =
        if let Some((ref snap, _)) = snapshot_restore {
            let control_lease = ControlPagesLease::acquire()?;
            let t_fork0 = unsafe { core::arch::x86_64::_rdtsc() };
            let (npt, clone_vm_id) = snap.fork_cow_npt()?;
            let tsc_hz = crate::cpu::tsc_hz().max(1);
            fork_us = ((unsafe { core::arch::x86_64::_rdtsc() }.wrapping_sub(t_fork0) as u128)
                * 1_000_000u128
                / (tsc_hz as u128)) as u64;
            crate::kprintln!(
                "[vm-snapshot] forked '{}' ({} vcpus, cookie_v={}) in {} us",
                snap.name,
                snap.manifest.vcpus.len(),
                snap.cookie_version(),
                fork_us,
            );
            let ram = GuestRamBacking::Sparse {
                vm_id: clone_vm_id,
                size_bytes: snap.guest_ram_bytes,
            };
            (
                snap.guest_ram_bytes,
                true,
                true,
                control_lease,
                ram,
                Some(npt),
            )
        } else {
            let bytes = (mem_mib.clamp(4, cranos_runtime::guest_memory::MAX_GUEST_RAM_MIB) << 20)
                .div_ceil(2 << 20)
                * (2 << 20);
            let use_demand_ram = gpu_iommu.is_none()
                && (demand_premap.is_some()
                    || snapshot_capture.is_some()
                    || smp_snapshot_capture.is_some())
                && bytes > cranos_runtime::guest_memory::DEMAND_INIT_MAPPED_BYTES;
            let use_sparse_ram =
                use_demand_ram || snapshot_capture.is_some() || smp_snapshot_capture.is_some();
            let control_lease = ControlPagesLease::acquire()?;
            let ram = if use_sparse_ram {
                GuestRamBacking::Sparse {
                    vm_id: mem::next_sparse_vm_id(),
                    size_bytes: bytes,
                }
            } else {
                GuestRamBacking::Contiguous(DisposableGuestRam::allocate(bytes)?)
            };
            (
                bytes,
                use_demand_ram,
                use_sparse_ram,
                control_lease,
                ram,
                None,
            )
        };
    let _ = bytes;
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
    // allocate and zero only the initial 128 MiB boot window upfront (~5 ms) from `FramePool`
    // and lazily claim/zero each remaining 2 MiB frame on first VMEXIT_NPF or host DMA write.
    // For CoW snapshot restores, zero bytes are scrubbed (0 ms).
    let scrub_start_ns = crate::cpu::now_nanos();
    let phys_cores = crate::smp::physical_cores();
    let mut scrub_workers = if phys_cores >= 2 {
        phys_cores.min(16)
    } else {
        1
    };
    let mut used_async_ap_scrub = false;
    if let Some((phys_base, _)) = ram.contiguous_lease() {
        let async_target = if cooperative {
            cranos_runtime::guest_memory::plan_async_ap_scrub_workers(
                phys_cores,
                initial_scrub_bytes,
            )
        } else {
            0
        };
        if async_target >= 2
            && let Some(actual_aps) =
                scrub_contiguous_ram_on_dedicated_aps(phys_base, initial_scrub_bytes, async_target)
                    .await
        {
            scrub_workers = actual_aps;
            used_async_ap_scrub = true;
        } else {
            let chunk: usize = if scrub_workers >= 2 {
                64 << 20
            } else {
                8 << 20
            };
            // Avoid yielding 48 times during multi-core GPU-service pre-warm scrub when dedicated
            // AP offload is unavailable, otherwise synchronous BSP boot probes delay launching
            // the GPU-service APs instead of overlapping nvidia.ko init with xHCI.
            let yield_during_scrub = cooperative && !(gpu_service_ctrl && scrub_workers >= 4);
            for offset in (0..initial_scrub_bytes).step_by(chunk) {
                let slab_len = chunk.min(initial_scrub_bytes - offset);
                let slab_base = phys_base + offset as u64;
                if scrub_workers >= 2 {
                    crate::smp::parallel_run(scrub_workers, &|worker, total| {
                        let range = cranos_runtime::guest_memory::scrub_worker_slice(
                            slab_len, worker, total,
                        );
                        if !range.is_empty() {
                            unsafe {
                                crate::mem::zero_bytes_fast(
                                    (slab_base + range.start as u64) as *mut u8,
                                    range.len(),
                                );
                            }
                        }
                    });
                } else {
                    unsafe {
                        crate::mem::zero_bytes_fast(slab_base as *mut u8, slab_len);
                    }
                }
                if yield_during_scrub {
                    cranos_runtime::checkpoint().await;
                }
            }
        }
    }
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
    let mut dynamic_npt = if let Some(npt) = restored_npt_opt.take() {
        Some(npt)
    } else if let Some(vm_id) = sparse_vm_id {
        Some(crate::npt::NptTable::new_guest_ram_sparse(
            ram_size,
            initial_scrub_bytes,
            || mem::alloc_sparse_guest_frame(vm_id),
        )?)
    } else if use_demand_ram {
        let (phys_base, _) = ram.contiguous_lease().expect("contiguous guest RAM");
        Some(crate::npt::NptTable::new_guest_ram_demand(
            phys_base,
            ram_size,
            initial_scrub_bytes,
        )?)
    } else if need_dynamic_npt {
        let (phys_base, _) = ram.contiguous_lease().expect("contiguous guest RAM");
        Some(crate::npt::NptTable::new_guest_ram(phys_base, ram_size)?)
    } else {
        None
    };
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
    let mut pci_rt = match (pci_passthrough, dynamic_npt.as_mut()) {
        (
            Some(
                mode @ (PciPassthroughMode::BareMetal(funcs)
                | PciPassthroughMode::BareMetalWithReset(funcs)),
            ),
            Some(npt),
        ) => {
            if iommu_guard.is_none() {
                return Err(String::from(
                    "bare-metal PCI passthrough requires an active AMD-Vi domain",
                ));
            }
            Some(
                crate::pci_passthrough::GpuPassthroughRuntime::attach_bare_metal(
                    funcs,
                    matches!(mode, PciPassthroughMode::BareMetalWithReset(_)),
                    ram_size as u64,
                    npt,
                    || {},
                )?,
            )
        }
        (Some(PciPassthroughMode::Synthetic(specs)), Some(npt)) => Some(
            crate::pci_passthrough::GpuPassthroughRuntime::new_synthetic(
                specs,
                ram_size as u64,
                npt,
                || {},
            )?,
        ),
        _ => None,
    };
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
    if smp_snapshot_capture
        .as_ref()
        .is_some_and(|cfg| cfg.app_key == cranos_runtime::linux_base::KEY)
    {
        mmio_bus.hide_disks_before_fork();
    }
    if use_demand_ram {
        mmio_bus.enable_balloon(ram_size, initial_scrub_bytes);
    }
    let mut local_venus_pump: Option<&mut LocalVenusPump<'_>> = None;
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
    let venus_grant = venus_lease.as_ref().map(|lease| lease.guest_info());
    let copy_has_card = snapshot_restore
        .as_ref()
        .is_some_and(|(snap, _)| snap.manifest.card(crate::svm_mmio::RENDER_BASE).is_some());
    if copy_has_card != venus_grant.is_some_and(|client| client.kept) {
        return Err(String::from(
            "the graphics card does not belong to this copy",
        ));
    }
    if let Some(ref mut vlease) = venus_lease {
        if let Some(npt) = dynamic_npt.as_mut() {
            vlease.map_kept_pages(npt)?;
        }
        mmio_bus.enable_venus(vlease.grant(), vlease.shm());
        if vlease.nvenc_enabled() {
            mmio_bus.enable_guest_nvenc(vlease.grant());
        }
        if vlease.vrbus_enabled() {
            mmio_bus.enable_guest_vr_bus(vlease.grant());
        }
    } else if let Some((grant, shm, bridge, pump)) = local_venus {
        mmio_bus.enable_venus_local(grant, shm, bridge);
        local_venus_pump = Some(pump);
    }
    if let Some((service, ref slots)) = storage_service {
        mmio_bus.attach_storage_partitions(service, slots);
        if let Some(vm_id) = sparse_vm_id {
            service.uses_ram(vm_id);
        }
    }
    let mut bsp_volume = None;
    if let Some(Window::Application(owner, render, volume)) = window {
        if let Some(backend) = render
            && backend != cranos_runtime::render::Backend::Venus
            && backend != cranos_runtime::render::Backend::DirectGpu
        {
            mmio_bus.enable_render(owner, backend);
        }
        if let Some(id) = volume {
            let vol = crate::guest_volume::ready(id).await?;
            if let Some((ref res, _)) = smp_vcpus
                && let crate::svm_smp::SmpSlot::App(slot_idx) = res.slot()
            {
                mmio_bus
                    .attach_volume_proxy(vol.len, &crate::svm_smp::SMP_APP_VOL_CHANNELS[slot_idx]);
                bsp_volume = Some(vol);
            } else {
                mmio_bus.attach_volume(vol);
            }
        }
    } else if window.is_none() {
        if let Some(cache) = builder_cache {
            mmio_bus.attach_builder_cache(cache);
        }
        if let Some(tc) = builder_toolchain {
            mmio_bus.attach_builder_toolchain(tc);
        }
    }
    if let (Some((ap_apic_id, _)), Some(pci)) = (dedicated_ap.as_ref(), pci_rt.as_mut()) {
        pci.set_msi_target_apic_id(*ap_apic_id);
    } else if let (Some((reservation, _)), Some(pci)) = (smp_vcpus.as_ref(), pci_rt.as_mut())
        && let Some(first_apic) = reservation.first_apic_id()
    {
        pci.set_msi_target_apic_id(first_apic);
    }

    let mut restored_regs = GuestRegs {
        rdi: initial_rdi,
        rsi: initial_rsi,
        ..Default::default()
    };
    let mut restored_fx = XsaveState::reset_default();
    let mut restored_xcr0 = 1u64;
    let mut restored_uart = Uart16550::for_window(window);
    let mut restored_apic_base = 0xFEE0_0900u64;
    let mut restored_pic_imr = 0xFFu8;
    let mut restored_pic_vec_base = 0u8;
    let mut restored_pic_icw_step = 0u8;
    let mut restored_pic_has_icw4 = false;
    let mut restored_pit = cranos_runtime::pit::Timer::new(crate::cpu::tsc_hz());

    let now_tsc = unsafe { core::arch::x86_64::_rdtsc() };
    let npt_root_pa = unsafe {
        core::ptr::write_bytes(pages.hsave_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.vmcb_pa as *mut u8, 0, 4096);
        core::ptr::write_bytes(pages.host_vmcb_pa as *mut u8, 0, 4096);
        // Intercept all legacy x86 I/O ports (0x0000..=0xFFFF) and all host MSRs except
        // VMLOAD/VMSAVE + VMCB.G_PAT isolated MSRs and read-only IA32_TSC.
        core::ptr::write_bytes(pages.iopm_pa as *mut u8, 0xFF, 12288);
        let msrpm = &mut *(pages.msrpm_pa as *mut [u8; cranos_runtime::svm_msrpm::MSRPM_BYTES]);
        cranos_runtime::svm_msrpm::init_guest_msrpm(msrpm);
        let npt_root_pa = if let Some(ref npt) = dynamic_npt {
            npt.root_pa()
        } else {
            let phys_base = mem_table.linear_base().expect("contiguous guest RAM");
            map_npt_2mib(pages, phys_base, ram_size);
            pages.npt_pml4_pa
        };

        let v = pages.vmcb_pa;
        // Intercept #DF (vector 8) before any unhandled fault can escalate to physical shutdown.
        wr_u32(v, VMCB_INTERCEPT_EXCEPTIONS, 1 << 8);
        // INTR (0) | NMI (1) | CPUID (18) | HLT (24) | IOIO (27) | MSR (28) | SHUTDOWN (31).
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC1,
            (1 << 0) | (1 << 1) | (1 << 18) | (1 << 24) | (1 << 27) | (1 << 28) | (1 << 31),
        );
        let host_xsave = probe_host_xsave_avx();
        wr_u32(
            v,
            VMCB_INTERCEPT_MISC2,
            (1 << 0)
                | (1 << 1)
                | if host_xsave.is_some() {
                    INTERCEPT_XSETBV
                } else {
                    0
                },
        ); // VMRUN | VMMCALL [| XSETBV]
        if (cooperative || pci_rt.is_some()) && crate::smp::lapic_timer_ready() {
            wr_u32(v, VMCB_INT_CTL, V_INTR_MASKING);
        }
        wr_u64(v, VMCB_IOPM_BASE_PA, pages.iopm_pa);
        wr_u64(v, VMCB_MSRPM_BASE_PA, pages.msrpm_pa);
        wr_u32(v, VMCB_GUEST_ASID, 1);
        wr_u8(v, VMCB_TLB_CONTROL, 1);
        wr_u64(v, VMCB_NP_ENABLE, 1);
        wr_u64(v, VMCB_N_CR3, npt_root_pa);

        if smp_vcpus.is_none()
            && let Some((ref snap, ref cookie)) = snapshot_restore
        {
            let vc = snap
                .manifest
                .vcpus
                .first()
                .ok_or_else(|| String::from("snapshot has no vCPU state"))?;
            crate::vm_snapshot_host::restore_vcpu_to_vmcb_full(
                v,
                vc,
                &mut restored_regs,
                &mut restored_fx,
                &mut restored_xcr0,
            );
            let dev = snap.manifest.device;
            restored_pic_imr = dev.pic_master_imr;
            restored_pic_vec_base = dev.pic_master_vec;
            if let Some(ref p) = snap.manifest.platform {
                restored_pic_icw_step = p.pic_icw_step;
                restored_pic_has_icw4 = p.pic_has_icw4;
                restored_uart.restore_state(dev.uart_ier, dev.uart_lcr, p.uart_mcr, p.uart_scr);
                restored_apic_base = p.lapic.apic_base;
                mmio_bus.restore_lapic(&p.lapic);
                mmio_bus.restore_virtio(&p.virtio_devs);
                restored_pit.restore_state(p.pit_access, p.pit_periodic, p.pit_period, now_tsc);
                // Keep guest TSC monotonic and continuous across capture -> restore (even after reboot).
                crate::guest_clock::resume(v, p.capture_tsc, snap.manifest.tsc_hz, now_tsc);
                if let Some(npt) = dynamic_npt.as_mut() {
                    crate::vm_snapshot_host::inject_cookie(
                        npt,
                        &mem_table,
                        sparse_vm_id,
                        p.cookie_gpa,
                        snap.cookie_version(),
                        cookie,
                        || wr_u8(v, VMCB_TLB_CONTROL, 1),
                    )?;
                }
            } else {
                restored_uart.restore_state(dev.uart_ier, dev.uart_lcr, 0, 0);
            }
        } else if snapshot_restore.is_none() {
            // Guest GDT at GPA 0x1800, 4-level identity page tables at 0x2000..0x7FFF.
            let _ = mem_table.write_u64(0x1800, 0);
            let (cs_sel, ds_sel, gdt_lim) = if linux_gdt {
                let _ = mem_table.write_u64(0x1808, 0);
                let _ = mem_table.write_u64(0x1810, 0x00AF_9A00_0000_FFFF); // 0x10: Linux __KERNEL_CS
                let _ = mem_table.write_u64(0x1818, 0x00CF_9200_0000_FFFF); // 0x18: Linux __KERNEL_DS
                (0x10u16, 0x18u16, 0x1Fu32)
            } else {
                let _ = mem_table.write_u64(0x1808, 0x00AF_9A00_0000_FFFF); // 0x08: 64-bit code
                let _ = mem_table.write_u64(0x1810, 0x00CF_9200_0000_FFFF); // 0x10: 64-bit data
                (0x08u16, 0x10u16, 0x17u32)
            };
            let _ = mem_table.write_u64(0x2000, 0x3000 | 0x03);
            let chunks = ((ram_layout.low_bytes() as usize) >> 21).min(MAX_NPT_PD_PAGES * 512);
            let pds = chunks.div_ceil(512);
            for pd_i in 0..pds {
                let pd_gpa = 0x4000u64 + (pd_i as u64) * 0x1000;
                let _ = mem_table.write_u64(0x3000 + (pd_i as u64) * 8, pd_gpa | 0x03);
            }
            for i in 0..chunks {
                let pd_off = 0x4000u64 + ((i / 512) as u64) * 0x1000 + ((i % 512) as u64) * 8;
                let _ = mem_table.write_u64(pd_off, ((i as u64) << 21) | 0x83);
            }

            if let Some(npt) = dynamic_npt.as_mut() {
                npt.ensure_ram_range_mapped_with(load_gpa, image.len(), || {
                    sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                })?;
                if let Some((pre_gpa, pre_len)) = demand_premap {
                    npt.ensure_ram_range_mapped_with(pre_gpa, pre_len, || {
                        sparse_vm_id.and_then(mem::alloc_sparse_guest_frame)
                    })?;
                }
            }
            if !mem_table.write_bytes(load_gpa, image) {
                return Err(String::from("failed to copy 64-bit guest image into RAM"));
            }
            setup_hook(&mem_table);
            if (gpu_service_ctrl || direct_gpu)
                && exact_bar1_overlap
                    == Some(cranos_runtime::bar1_console::Bar1ConsoleOverlap::BaseAligned)
                && let Some(ref outer) = display_outer_guard
                && let Some(generation) = outer.generation
                && let Some(bar1_spec) = pci_rt
                    .as_ref()
                    .and_then(crate::pci_passthrough::GpuPassthroughRuntime::primary_bar1_spec)
            {
                configure_gpu_service_screen_info(&mem_table, initial_rsi, generation, bar1_spec);
            }

            write_seg(v, SAVE_ES, ds_sel, 0x0093, 0xFFFF_FFFF, 0);
            write_seg(v, SAVE_CS, cs_sel, 0x029B, 0xFFFF_FFFF, 0);
            write_seg(v, SAVE_SS, ds_sel, 0x0093, 0xFFFF_FFFF, 0);
            write_seg(v, SAVE_DS, ds_sel, 0x0093, 0xFFFF_FFFF, 0);
            write_seg(v, SAVE_GDTR, 0, 0, gdt_lim, 0x1800);
            write_seg(v, SAVE_IDTR, 0, 0, 0, 0);
            wr_u8(v, SAVE_CPL, 0);
            wr_u64(v, SAVE_EFER, EFER_SVME | EFER_NXE | EFER_LMA | EFER_LME);
            wr_u64(v, SAVE_CR4, (1 << 10) | (1 << 9) | (1 << 5) | (1 << 4)); // OSXMMEXCPT | OSFXSR | PAE | PSE
            wr_u64(v, SAVE_CR3, 0x2000);
            wr_u64(v, SAVE_CR0, (1 << 31) | (1 << 4) | 1); // PG | ET | PE
            wr_u64(v, SAVE_DR7, 0x0400);
            wr_u64(v, SAVE_DR6, 0xFFFF_0FF0);
            wr_u64(v, SAVE_RFLAGS, 0x0002);
            wr_u64(v, SAVE_RIP, entry_gpa);
            wr_u64(v, SAVE_RSP, initial_rsp);
            wr_u64(v, SAVE_RAX, 0);
            wr_u64(v, SAVE_G_PAT, 0x0007_0406_0007_0406);
        }
        npt_root_pa
    };
    let mut timed_out = false;
    let (
        mut display_inner_guard,
        mut pci_rt,
        mut dynamic_npt,
        mmio_bus,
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
    ) = if let Some((reservation, bsp_blk_ro)) = smp_vcpus {
        let smp_dev = crate::svm_smp::SmpDevices {
            pci_rt,
            mmio_bus,
            uart: Uart16550::for_window(window),
            serial_out: Vec::new(),
            pit: cranos_runtime::pit::Timer::new(crate::cpu::tsc_hz()),
            last_tick: now_tsc,
            pic_icw_step: 0,
            pic_has_icw4: false,
            pic_vec_base: 0,
            pic_imr: 0xFF,
            next_device_irq: 0,
            shutdown: None,
            captured_snapshot_us: 0,
            window_presents: 0,
            window_rejected: 0,
            window_w: 0,
            window_h: 0,
            window_rgba: Vec::new(),
            input_events,
            event_cursor: 0,
            total_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            cpuid_exits: 0,
            intr_exits: 0,
            mmio_exits: 0,
            exit_code: 0,
            exit_info1: 0,
            exit_info2: 0,
            guest_rax: 0,
            guest_rip: 0,
            guest_cr2: 0,
            guest_cr3: 0,
            guest_cr4: 0,
        };
        let (npt_out, dev) = crate::svm_smp::run_smp_guest(crate::svm_smp::SmpRunArgs {
            reservation,
            pages,
            mem: Arc::clone(&mem_table),
            sparse_vm_id,
            npt_root_pa,
            entry_gpa,
            initial_rsi,
            initial_rsp,
            window,
            surface,
            direct_gpu,
            gpu_service_ctrl,
            storage_service: storage_service.map(|(service, _)| service),
            venus_grant,
            npt: dynamic_npt,
            devices: smp_dev,
            bsp_blk_ro,
            bsp_volume,
            asked_ns,
            snapshot_capture: smp_snapshot_capture,
            snapshot_restore: snapshot_restore.take(),
        })
        .await?;
        (
            display_inner_guard,
            dev.pci_rt,
            npt_out,
            dev.mmio_bus,
            dev.shutdown,
            // The AP pool preempts its guests. They have no budget.
            None,
            dev.exit_code,
            dev.exit_info1,
            dev.exit_info2,
            dev.guest_rax,
            dev.guest_rip,
            dev.guest_cr2,
            dev.guest_cr3,
            dev.guest_cr4,
            dev.total_exits,
            dev.io_exits,
            dev.msr_exits,
            dev.cpuid_exits,
            0,
            dev.intr_exits,
            dev.mmio_exits,
            dev.window_presents,
            dev.window_rejected,
            dev.window_w,
            dev.window_h,
            dev.window_rgba,
            0,
            0,
            0,
            0,
            0,
            dev.serial_out,
            dev.captured_snapshot_us,
        )
    } else {
        let single_snap_guard = if let Some(Window::Application(id, ..)) = window
            && let Some(cfg) = &smp_snapshot_capture
        {
            SINGLE_VCPU_SAVE_ORDER.open(cfg.copies);
            SINGLE_VCPU_SNAP_SURFACE.store(id.surface, Ordering::Release);
            SingleVcpuSnapGuard(id.surface)
        } else {
            SingleVcpuSnapGuard(0)
        };
        let single_snap_name = snapshot_capture.or_else(|| {
            smp_snapshot_capture
                .as_ref()
                .map(|c| cranos_runtime::vm_snapshot::cache_name(&c.app_key))
        });
        let mut state = Box::new(VmExecState {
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
            timed: linux_gdt,
            input_events,
            regs: restored_regs,
            host_fx: XsaveState::reset_default(),
            guest_fx: restored_fx,
            host_xsave: probe_host_xsave_avx(),
            guest_xcr0: restored_xcr0,
            serial_out: Vec::new(),
            uart: restored_uart,
            apic_base: restored_apic_base,
            pit: restored_pit,
            halted: false,
            last_tick: now_tsc,
            pic_icw_step: restored_pic_icw_step,
            pic_has_icw4: restored_pic_has_icw4,
            pic_vec_base: restored_pic_vec_base,
            pic_imr: restored_pic_imr,
            next_device_irq: 0,
            slice_cycles: (crate::cpu::tsc_hz() / 250).max(1),
            tick_cycles: (crate::cpu::tsc_hz() / 1000).max(1),
            slice_start: now_tsc,
            yield_reason: YieldReason::None,
            budget: Budget::new(window, MAX_GUEST_TSC_CYCLES, max_exits),
            policy_epoch: 0,
            vmcb_clean_supported: probe().vmcb_clean,
            vmcb_clean: 0,
            halt_poll: cranos_runtime::vlapic::HaltPollState::new(
                crate::cpu::tsc_hz(),
                SERVICE_HALT_POLL_START_US,
                SERVICE_HALT_POLL_MAX_US,
            ),
            service_exits: [0; SERVICE_EXIT_STAT_COUNT],
            service_exit_batch: 0,
            total_exits: 0,
            io_exits: 0,
            msr_exits: 0,
            cpuid_exits: 0,
            pause_exits: 0,
            intr_exits: 0,
            mmio_exits: 0,
            shutdown: None,
            exhausted: None,
            window_presents: 0,
            last_nvenc_frames: 0,
            window_rejected: 0,
            window_w: 0,
            window_h: 0,
            window_rgba: Vec::new(),
            window_staging: Vec::new(),
            event_cursor: 0,
            exit_code: 0,
            exit_info1: 0,
            exit_info2: 0,
            snapshot_capture_name: single_snap_name,
            snapshot_app_cfg: smp_snapshot_capture,
            captured_snapshot_us: 0,
        });

        if let Some((_ap_apic_id, mut bsp_blk_file)) = dedicated_ap {
            AP_GPU_STOP.store(false, Ordering::Release);
            crate::gpu_bridge::set_service_dedicated_ap(true);
            let state_ptr = (&mut *state as *mut VmExecState<'_>) as *mut ();
            if unsafe { crate::smp::spawn_dedicated_ap(ap_svm_entry, state_ptr) }.is_none() {
                crate::gpu_bridge::set_service_dedicated_ap(false);
                return Err(String::from(
                    "failed to spawn dedicated AP for GPU-service VM",
                ));
            }
            // `ap_guard` is declared AFTER `state` so even if this future is cancelled at
            // `.await`, `DedicatedApGuard::drop` stops and joins the AP before `state`,
            // `pci_rt`, `dynamic_npt`, `iommu_guard`, or `ram` can drop.
            let ap_guard = DedicatedApGuard;
            while !crate::smp::is_dedicated_ap_done() {
                let batch_deadline = crate::cpu::now_nanos().saturating_add(2_000_000);
                while AP_GPU_BLK_CHANNEL.service_once(&mut bsp_blk_file) {
                    if crate::cpu::now_nanos() >= batch_deadline {
                        break;
                    }
                    // Catch immediate sequential block reads during boot without sleeping.
                    let wait_until = crate::cpu::now_nanos().saturating_add(150_000);
                    while !AP_GPU_BLK_CHANNEL.has_pending()
                        && !crate::smp::is_dedicated_ap_done()
                        && crate::cpu::now_nanos() < wait_until
                    {
                        core::hint::spin_loop();
                    }
                }
                crate::gpu_bridge::drain_pending_fb_updates();
                if crate::gpu_bridge::is_service_stopping() {
                    crate::smp::wake_dedicated_ap();
                }
                cranos_runtime::checkpoint().await;
            }
            drop(ap_guard);
            crate::gpu_bridge::drain_pending_fb_updates();
        } else {
            unsafe {
                let v = state.pages.vmcb_pa;
                let orig_efer = rdmsr(MSR_EFER);
                let orig_hsave = rdmsr(MSR_VM_HSAVE_PA);
                let mut memory = crate::guest_room::Watch::of(surface, sparse_vm_id);
                wrmsr(MSR_EFER, orig_efer | EFER_SVME);
                wrmsr(MSR_VM_HSAVE_PA, state.pages.hsave_pa);
                loop {
                    match state.run_one_exit(false, None) {
                        StepOutcome::Continue => {
                            if deadline_ns.is_some_and(|d| crate::cpu::now_nanos() >= d) {
                                timed_out = true;
                                break;
                            }
                            continue;
                        }
                        StepOutcome::Exit => break,
                        StepOutcome::Yield => {
                            if deadline_ns.is_some_and(|d| crate::cpu::now_nanos() >= d) {
                                timed_out = true;
                                break;
                            }
                            let elapsed =
                                core::arch::x86_64::_rdtsc().wrapping_sub(state.slice_start);
                            let idle_poll = state.yield_reason == YieldReason::Idle;
                            if !idle_poll {
                                crate::power::note_guest_activity(
                                    state.gpu_service_ctrl
                                        || state.direct_gpu
                                        || state.venus_grant.is_some(),
                                );
                            }
                            if state.gpu_service_ctrl
                                && crate::gpu_bridge::is_service_ready()
                                && !crate::gpu_bridge::is_service_stopping()
                            {
                                state.budget.renew_service(elapsed);
                            } else {
                                let (nvenc_active, nvenc_frames) = state
                                    .venus_grant
                                    .filter(|info| info.nvenc)
                                    .map_or((false, 0), |info| {
                                        crate::gpu_bridge::nvenc_budget_state(info.grant)
                                    });
                                let nvenc_progressed =
                                    nvenc_active && nvenc_frames > state.last_nvenc_frames;
                                if nvenc_progressed {
                                    state.last_nvenc_frames = nvenc_frames;
                                }
                                let has_output = state.window_presents != 0 || nvenc_active;
                                state.budget.suspend(
                                    elapsed,
                                    idle_poll || nvenc_progressed,
                                    has_output,
                                );
                            }
                            state.yield_reason = YieldReason::None;
                            // VMEXIT has already restored host FP state. Never suspend
                            // with the guest HSAVE page or SVME installed. Dropping the
                            // suspended future releases its arena via DisposableGuestRam.
                            wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
                            wrmsr(MSR_EFER, orig_efer);
                            memory.look();
                            cranos_runtime::checkpoint().await;
                            if state.gpu_service_ctrl && crate::gpu_bridge::is_service_stopping() {
                                wrmsr(MSR_EFER, orig_efer | EFER_SVME);
                                wrmsr(MSR_VM_HSAVE_PA, state.pages.hsave_pa);
                                break;
                            }
                            wrmsr(MSR_EFER, orig_efer | EFER_SVME);
                            wrmsr(MSR_VM_HSAVE_PA, state.pages.hsave_pa);
                            // Other guests use the same ASID while this future sleeps.
                            // Flush before resuming with this guest's NPT root.
                            wr_u8(v, VMCB_TLB_CONTROL, 1);
                            let resumed = core::arch::x86_64::_rdtsc();
                            if state.mmio_bus.has_gpu_ctrl() {
                                let dyn_npt = &mut state.dynamic_npt;
                                let vmcb_clean = &mut state.vmcb_clean;
                                let mut ensure_ram = |gpa: u64, len: usize| {
                                    dyn_npt.as_mut().is_none_or(|npt| {
                                        npt.ensure_ram_range_writable_with(
                                            gpa,
                                            len,
                                            || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                                            || {
                                                wr_u8(v, VMCB_TLB_CONTROL, 1);
                                                *vmcb_clean &= !VMCB_CLEAN_NP;
                                            },
                                        )
                                        .is_ok()
                                    })
                                };
                                let _ = state
                                    .mmio_bus
                                    .pump_gpu_ctrl_with_ram(&state.mem, &mut ensure_ram);
                            }
                            if let Some(npt) = state.dynamic_npt.as_mut()
                                && state.mmio_bus.venus_grant().is_some()
                            {
                                let _ = state.mmio_bus.pump_venus_completions(
                                    npt,
                                    || wr_u8(v, VMCB_TLB_CONTROL, 1),
                                    || sparse_vm_id.and_then(mem::alloc_sparse_guest_frame),
                                    &state.mem,
                                );
                            }
                            // Real 8259A PIC priority 0: deliver any overdue PIT timer tick before
                            // device IRQs so continuous GPU/control/audio traffic never starves hrtimers.
                            let _ = state.deliver_due_pit();
                            // Offer one coalesced timer tick on wake while respecting guest PIC,
                            // interrupt shadow, and any already pending device event.
                            if (idle_poll
                                && resumed.wrapping_sub(state.last_tick) >= state.tick_cycles
                                || state.mmio_bus.gpu_ctrl_irq_pending()
                                || state.mmio_bus.render_irq_pending())
                                && (rd_u64(v, VMCB_INT_SHADOW) & 1) == 0
                                && let Some(irq) = pending_device_irq(
                                    &state.mmio_bus,
                                    state.pic_imr,
                                    &mut state.next_device_irq,
                                )
                                .or_else(|| (!state.pit.configured()).then_some(0))
                            {
                                let _ = state.inject_pic_irq(irq);
                            }
                            state.slice_start = resumed;
                        }
                    }
                }
                wrmsr(MSR_VM_HSAVE_PA, orig_hsave);
                wrmsr(MSR_EFER, orig_efer);
            }
        }

        let guest_rax = unsafe { rd_u64(pages.vmcb_pa, SAVE_RAX) };
        let guest_rip = unsafe { rd_u64(pages.vmcb_pa, SAVE_RIP) };
        let guest_cr2 = unsafe { rd_u64(pages.vmcb_pa, SAVE_CR2) };
        let guest_cr3 = unsafe { rd_u64(pages.vmcb_pa, SAVE_CR3) };
        let guest_cr4 = unsafe { rd_u64(pages.vmcb_pa, SAVE_CR4) };
        drop(single_snap_guard);
        let st = *state;
        (
            st.display_inner_guard,
            st.pci_rt,
            st.dynamic_npt,
            st.mmio_bus,
            st.shutdown,
            st.exhausted,
            st.exit_code,
            st.exit_info1,
            st.exit_info2,
            guest_rax,
            guest_rip,
            guest_cr2,
            guest_cr3,
            guest_cr4,
            st.total_exits,
            st.io_exits,
            st.msr_exits,
            st.cpuid_exits,
            st.pause_exits,
            st.intr_exits,
            st.mmio_exits,
            st.window_presents,
            st.window_rejected,
            st.window_w,
            st.window_h,
            st.window_rgba,
            st.regs.r8,
            st.regs.r9,
            st.regs.r10,
            st.regs.r11,
            st.regs.r12,
            st.serial_out,
            st.captured_snapshot_us,
        )
    };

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
            pci.teardown(npt, || unsafe { wr_u8(pages.vmcb_pa, VMCB_TLB_CONTROL, 1) });
            stats
        } else {
            (0, 0, None)
        };
    if let (Some(lease), Some(npt)) = (venus_lease.as_mut(), dynamic_npt.as_mut()) {
        lease.detach_with_npt(npt, || unsafe { wr_u8(pages.vmcb_pa, VMCB_TLB_CONTROL, 1) });
    }
    drop(pci_rt.take());
    let (cow_faults, demand_faults) = dynamic_npt.as_ref().map_or((0u64, 0u64), |npt| {
        (npt.cow_fault_count(), npt.demand_fault_count())
    });
    if let Some(ref snap) = restore_snap_keep {
        snap.record_cow_faults(cow_faults);
    }
    if use_demand_ram && let Some(ref npt) = dynamic_npt {
        let faults = npt.demand_fault_count();
        let reclaimed = mmio_bus.balloon_reclaimed_2m_chunks();
        if faults > 0 || reclaimed > 0 {
            let own = sparse_vm_id.map(mem::guest_frames).unwrap_or_default();
            // The measured values for the start and for the reserve of a guest come from this line.
            let picture = format_mib_opt_stack(own.at_picture.map(|frames| frames << 21));
            let growth = format_mib_opt_stack(own.growth_bytes());
            crate::kprintln!(
                "[guest-ram] sparse={} demand_faults={} faulted={}MiB cow_faults={} balloon_reclaimed={}MiB total={}MiB most={}MiB at_picture={} growth_after_picture={}",
                use_sparse_ram,
                faults,
                faults * 2,
                cow_faults,
                reclaimed * 2,
                ram_size >> 20,
                own.most * 2,
                picture.as_str(),
                growth.as_str(),
            );
        }
    }
    drop(dynamic_npt.take());
    let iommu_summary = iommu_guard.map(|guard| {
        let summary = guard
            .release_with_reset(cranos_runtime::iommu_domain::TeardownReset::FlrSupportedFuncs)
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
    });
    if let Some(outer) = display_outer_guard {
        let flr_ok = iommu_summary
            .as_ref()
            .is_none_or(|s| s.flr_ok && s.cmd_restored);
        outer.finish(flr_ok);
    }
    let contiguous_lease = ram.contiguous_lease().map(|(_, l)| l);
    // A failed drain can leave DMA active. Do not inspect even the first
    // pixel until the domain has returned this exact lease to CPU ownership.
    if let Some(lease) = contiguous_lease
        && !mem::vm_arena_accessible(lease)
    {
        return Err("guest RAM quarantined after DMA teardown".into());
    }
    let mut shared_px = [0u8; 4];
    unsafe {
        let _ = mem_table.read_bytes(SHARED_FB_GPA, &mut shared_px);
    }
    inspect_hook(&mem_table);
    drop(mem_table);
    drop(ram);
    drop(restore_snap_keep);
    drop(control_lease);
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
        arena_bytes_during,
        timed_out,
        cow_faults,
        demand_faults,
        fork_us,
        captured_snapshot_us,
    })
}

/// Structured result of booting a candidate CranOS higher-half kernel ELF inside an isolated
/// disposable AMD SVM test guest before physical Slot B staging.
#[derive(Clone, Debug)]
pub struct CandidateKernelGuestReport {
    pub passed: bool,
    pub marker_seen: bool,
    pub exit_code: u64,
    pub guest_rax: u64,
    pub guest_rip: u64,
    pub total_exits: u32,
    pub elapsed_ms: u64,
    pub mem_mib: usize,
    pub arena_reclaimed: bool,
    pub serial: String,
    pub failure_reason: Option<String>,
}

/// Executes a validated candidate CranOS kernel ELF (`x86_64-cranos` higher-half ABI) inside a
/// disposable AMD SVM test guest with synthetic `BootInfo`, guarded 1 MiB stack, emulated COM1,
/// cooperative yielding, hard timeout, and guaranteed 100% guest RAM reclaim.
pub async fn run_candidate_kernel_guest(
    elf: &[u8],
    timeout_ms: u64,
    max_exits: u32,
) -> Result<CandidateKernelGuestReport, String> {
    let plan = cranos_runtime::kernel_guest::plan_candidate_kernel(elf).map_err(String::from)?;
    let _caps = require_svm_caps()?;
    let baseline = mem::vm_arena_used_bytes();
    let t0_ns = crate::cpu::now_nanos();
    let deadline_ns = t0_ns.saturating_add(timeout_ms.clamp(100, 30_000).saturating_mul(1_000_000));
    let mut setup_err: Option<&'static str> = None;

    let plan_ref = &plan;
    let setup_err_ref = &mut setup_err;
    let run_res = unsafe {
        run_guest_sliced(
            GuestLaunch {
                mem_mib: plan.mem_mib,
                load_gpa: 0x8000,
                entry_gpa: plan.entry_va,
                initial_rdi: plan.boot_info_gpa,
                initial_rsi: 0,
                initial_rsp: plan.stack_top_va,
                linux_gdt: false,
                image: &[],
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits: max_exits.clamp(64, 500_000),
                deadline_ns: Some(deadline_ns),
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            move |gbase, ram_bytes| {
                let ram = core::slice::from_raw_parts_mut(gbase as *mut u8, ram_bytes);
                if let Err(err) =
                    cranos_runtime::kernel_guest::populate_guest_memory(plan_ref, elf, ram)
                {
                    *setup_err_ref = Some(err);
                }
            },
            |_, _| {},
            true,
            None,
        )
        .await
    };
    let elapsed_ms = crate::cpu::now_nanos().saturating_sub(t0_ns) / 1_000_000;
    let arena_reclaimed = mem::vm_arena_used_bytes() == baseline;

    if let Some(err) = setup_err {
        return Err(String::from(err));
    }
    let r = run_res?;
    let serial = String::from_utf8_lossy(&r.serial_out).into_owned();
    let hit_limit = r.timed_out || r.total_exits >= max_exits.clamp(64, 500_000);
    let verdict = cranos_runtime::kernel_guest::evaluate_candidate_exit(
        r.exit_code,
        r.guest_rax,
        &serial,
        hit_limit,
        arena_reclaimed,
    );
    let (passed, marker_seen, failure_reason) = match verdict {
        cranos_runtime::kernel_guest::CandidateGuestVerdict::Passed { marker_seen } => {
            (true, marker_seen, None)
        }
        cranos_runtime::kernel_guest::CandidateGuestVerdict::Failed { reason } => (
            false,
            serial.contains("[CANDIDATE_GUEST_OK]"),
            Some(format_candidate_failure_reason(
                reason,
                r.timed_out,
                elapsed_ms,
                r.exit_code,
                r.guest_rax,
                r.guest_rip,
            )),
        ),
    };
    Ok(CandidateKernelGuestReport {
        passed,
        marker_seen,
        exit_code: r.exit_code,
        guest_rax: r.guest_rax,
        guest_rip: r.guest_rip,
        total_exits: r.total_exits,
        elapsed_ms,
        mem_mib: plan.mem_mib,
        arena_reclaimed,
        serial,
        failure_reason,
    })
}

/// Direct-boots a 64-bit long-mode guest binary inside a disposable upper-arena RAM slice
/// with 4-level identity guest paging, 4-level AMD `NPT`, and full `IOPM`/`MSRPM` isolation.
/// All guest RAM is automatically reclaimed before returning.
pub fn run_guest_64(
    mem_mib: usize,
    load_gpa: u64,
    entry_gpa: u64,
    initial_rsi: u64,
    image: &[u8],
    max_exits: u32,
) -> Result<GuestRunResult, String> {
    unsafe {
        run_guest_64_ex(
            GuestLaunch {
                mem_mib,
                load_gpa,
                entry_gpa,
                initial_rdi: 0,
                initial_rsi,
                initial_rsp: 0x000F_F000,
                linux_gdt: false,
                image,
                input_events: &[],
                blk_ro: crate::svm_mmio::BlkBacking::Slice(&[]),
                blk_rw: crate::svm_mmio::BlkBacking::Slice(&[]),
                console_rx: &[],
                max_exits,
                deadline_ns: None,
                gpu_iommu: None,
                pci_passthrough: None,
                gpu_service_ctrl: false,
                direct_gpu: false,
                dedicated_ap: None,
                smp_vcpus: None,
                venus_lease: None,
                local_venus: None,
            },
            |_, _| {},
            |_, _| {},
        )
    }
}
