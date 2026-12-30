use alloc::vec::Vec;
use core::arch::asm;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_boot_info::BootInfo;
use cranos_boot_info::slots::{BootInfoV2, BootUpdate};
use cranos_runtime::kernel_lib_npt_pass2_hotpath::{StackPanicBuf, format_panic_banner_into};

use crate::{
    acpi, boot_trace, cpu, crash_log, dev_loop, driver_host, fat32, fb, forensics, hda,
    hw_watchdog, i2c_hid, interactive, kprintln, live_window, local_time, lock_screen, mem, native,
    nvme, opened_files, pci, persist, power, ps2, ring0, s3_sleep, sandbox, shader_pack_store, smp,
    system_config, tasks, toolchain_bootstrap, xhci,
};

pub(super) struct PlatformInputs<'a> {
    pub(super) boot_info: &'static BootInfo,
    pub(super) extended: Option<&'static BootInfoV2>,
    pub(super) update: Option<BootUpdate>,
    pub(super) roots: Option<[u8; 8]>,
    pub(super) feats: &'a cpu::CpuFeatures,
    pub(super) tsc_hz: u64,
    pub(super) mem_stats: &'a mem::MemoryStats,
    pub(super) trial_watchdog_secs: u32,
}

pub(super) struct PlatformState {
    pub(super) pci_buses: usize,
    pub(super) esp_vols: usize,
    pub(super) diagnostics: bool,
    pub(super) barrier_ns: u64,
    pub(super) worker_mask: u64,
    pub(super) early_xhci_none: bool,
}

pub(super) fn parse_boot_info(
    boot_info_ptr: u64,
    has_update: bool,
) -> (
    &'static BootInfo,
    Option<&'static BootInfoV2>,
    Option<BootUpdate>,
) {
    let boot_info = unsafe { &*(boot_info_ptr as *const BootInfo) };
    let extended = has_update.then(|| unsafe { &*(boot_info_ptr as *const BootInfoV2) });
    let update = extended.map(|b| b.update);
    (boot_info, extended, update)
}

pub(super) fn run_candidate_guest_if_active(boot_info: &BootInfo, mem_stats: &mem::MemoryStats) {
    if boot_info.active_slot != cranos_boot_info::CANDIDATE_GUEST_SLOT {
        return;
    }
    std::panic::set_hook(std::boxed::Box::new(|info| {
        kprintln!("CRANOS CANDIDATE PANIC: {}", info);
        unsafe {
            asm!(
                "vmmcall",
                in("rax") cranos_boot_info::CANDIDATE_GUEST_PANIC_VMMCALL,
                options(nomem, nostack)
            );
            loop {
                asm!("cli; hlt", options(nomem, nostack));
            }
        }
    }));
    let mut probe_vec = Vec::with_capacity(1024);
    for i in 0..1024u32 {
        probe_vec.push(i.wrapping_mul(2654435761));
    }
    assert_eq!(probe_vec.len(), 1024);
    assert!(mem_stats.total_bytes >= 32 * 1024 * 1024);
    let digest = cranos_boot_info::digest::sha256(b"cranos-candidate-guest");
    assert_ne!(digest, [0u8; 32]);
    kprintln!(
        "[CANDIDATE_GUEST_OK] ram_mib={} kernel_size={}",
        mem_stats.total_bytes / (1024 * 1024),
        boot_info.kernel_size
    );
    unsafe {
        asm!(
            "vmmcall",
            in("rax") cranos_boot_info::CANDIDATE_GUEST_OK_VMMCALL,
            options(nomem, nostack)
        );
        loop {
            asm!("cli; hlt", options(nomem, nostack));
        }
    }
}

pub(super) fn install_panic_hook() {
    std::panic::set_hook(std::boxed::Box::new(|info| {
        hda::stop();
        power::restore_auto_fans();
        let mut panic_buf = StackPanicBuf::<1024>::new();
        let msg = format_panic_banner_into(&mut panic_buf, core::format_args!("{info}"));
        kprintln!("\n=== {} ===", msg);
        crash_log::record(msg);
        fb::diag_panic_banner(msg);
        cpu::busy_wait_us(12_000_000);
        cpu::reboot();
    }));
}

pub(super) fn init_platform(
    inputs: PlatformInputs<'_>,
    trace: &mut boot_trace::Trace,
) -> PlatformState {
    let PlatformInputs {
        boot_info,
        extended,
        update,
        roots,
        feats,
        tsc_hz,
        mem_stats,
        trial_watchdog_secs,
    } = inputs;

    cpu::set_identity_range_cache_attr(
        boot_info.pml4_phys_addr,
        boot_info.fb.phys_addr,
        boot_info.fb.size,
        cpu::PAT_WC_BITS,
    );

    kprintln!("CPU: {}", feats.brand_str());
    kprintln!(
        "SIMD: AVX2={} FMA={} F16C={} AVX-VNNI={} 1GiB-Pages={} PAT={}",
        feats.avx2,
        feats.fma,
        feats.f16c,
        feats.avx_vnni,
        boot_info.has_1gib_pages != 0,
        feats.pat
    );
    kprintln!(
        "TSC: {} MHz | RAM: {} MiB (Arena: {} MiB) | GOP: {}x{} @ {:#x}",
        tsc_hz / 1_000_000,
        mem_stats.total_bytes / (1024 * 1024),
        mem_stats.model_arena_cap / (1024 * 1024),
        boot_info.fb.width,
        boot_info.fb.height,
        boot_info.fb.phys_addr
    );

    acpi::register_rsdp(boot_info.acpi_rsdp_addr);
    cpu::begin_rate(acpi::timer_port());
    forensics::init(boot_info);
    s3_sleep::init(boot_info.pml4_phys_addr, boot_info.acpi_rsdp_addr);
    let pending_smp = smp::begin_init(boot_info.acpi_rsdp_addr, boot_info.pml4_phys_addr);
    power::init();
    local_time::follow_hardware_clock();
    trace.mark("smp_init");
    fb::diag_strip(4, 0x0038_BDF8, 6);

    ps2::init();
    trace.mark("ps2");
    i2c_hid::init(boot_info.pml4_phys_addr);
    trace.mark("i2c");
    let (devices, pci_buses) = pci::discover(roots);
    trace.mark("pci");
    nvme::init(
        boot_info.pml4_phys_addr,
        devices,
        extended.map_or([0; 16], |b| b.esp_guid),
    );
    trace.mark("nvme");
    ring0::init(boot_info.pml4_phys_addr);
    let is_trial_boot = update.is_some_and(|u| u.trial_boot != 0);
    hw_watchdog::init(boot_info.watchdog_secs, trial_watchdog_secs, is_trial_boot);
    fat32::init(0);
    let esp_vols = fat32::esp_count();
    // Read one byte beyond the expected value. An invalid or truncated
    // diagnostic request must not start benchmarks on an ordinary boot.
    let diagnostics = esp_vols > 0
        && matches!(
            fat32::read_file("/esp/EFI/cranos/SELFTEST", 3).as_deref(),
            Ok(b"1\n")
        );
    trace.mark("esp");

    smp::finish_init(pending_smp, boot_info.pml4_phys_addr);
    trace.mark("smp");

    let worker_mask = AtomicU64::new(0);
    let t0 = cpu::now_nanos();
    for _ in 0..200 {
        smp::parallel_run(smp::physical_cores(), &|wid, _total| {
            worker_mask.fetch_or(1u64 << wid, Ordering::Relaxed);
        });
    }
    let barrier_ns = cpu::now_nanos().saturating_sub(t0) / 200;
    let worker_mask = worker_mask.load(Ordering::Relaxed);
    kprintln!(
        "[smp] 200 barriers across {} physical cores ({} logical): {} ns/barrier (mask={:#x})",
        smp::physical_cores(),
        smp::online_cores(),
        barrier_ns,
        worker_mask
    );

    trace.mark("barriers");
    // Start non-blocking xHCI BIOS handoff and HCRST reset strictly after SMP bringup and the
    // barrier check: writing USBLEGSUP OS-owned triggers UEFI SMM handoff SMIs, which stalled
    // AP SIPI wakeups by ~389 ms on bare metal when fired during the INIT->SIPI window.
    let early_xhci_none = xhci::begin_init(devices);
    if !early_xhci_none {
        xhci::step_init_pre_frame(boot_info.pml4_phys_addr);
    }
    sandbox::init(boot_info.pml4_phys_addr, diagnostics);
    trace.mark("sandbox");
    if esp_vols > 0 {
        persist::auto_load_if_present();
        system_config::restore();
        lock_screen::restore();
        tasks::restore();
        interactive::restore();
        native::restore();
        driver_host::restore();
        dev_loop::restore();
        toolchain_bootstrap::restore();
        shader_pack_store::restore();
        live_window::restore_catalog();
        opened_files::restore();
    }
    trace.mark("catalog");
    if !early_xhci_none {
        xhci::step_init_pre_frame(boot_info.pml4_phys_addr);
    }

    PlatformState {
        pci_buses,
        esp_vols,
        diagnostics,
        barrier_ns,
        worker_mask,
        early_xhci_none,
    }
}
