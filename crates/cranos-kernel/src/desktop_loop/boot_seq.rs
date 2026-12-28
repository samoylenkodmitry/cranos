use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::arch::asm;
use core::sync::atomic::{AtomicU64, Ordering};

use cranos_boot_info::BootInfo;
use cranos_runtime::idle::Idle;
use cranos_runtime::kernel_lib_npt_pass2_hotpath::{StackPanicBuf, format_panic_banner_into};
use cranos_runtime::kernel_lib_spine_hotpath::{format_dims_x, join2};
use cranpose_services::SystemTheme;

use crate::cranpose_host::{CranposeHost, PointerButton};
#[cfg(feature = "desktop-demo")]
use crate::demo_host;
use crate::desktop_host::*;
use crate::desktop_llm::*;
use crate::desktop_nav::*;
use crate::desktop_selftest::*;
use crate::llm_session::LlmSession;
#[cfg(feature = "wgpu-custom")]
use crate::render_bench;
use crate::ui::{CranosApp, SystemSummary, UiHandle, UiShared};
use crate::*;

use super::{DesktopLoop, mark_ready};

pub(super) fn init(ctx: KernelMainAfterStd) -> DesktopLoop {
    let KernelMainAfterStd {
        boot_info_ptr,
        external_app,
        mut trace,
        has_update,
        roots,
        feats,
        tsc_hz,
        tsc_source,
        mem_stats,
        trial_watchdog_secs,
    } = ctx;
    let boot_info = unsafe { &*(boot_info_ptr as *const BootInfo) };
    let extended = has_update
        .then(|| unsafe { &*(boot_info_ptr as *const cranos_boot_info::slots::BootInfoV2) });
    let update = extended.map(|b| b.update);

    if boot_info.active_slot == cranos_boot_info::CANDIDATE_GUEST_SLOT {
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
    // Kick off non-blocking xHCI BIOS handoff / HCRST reset immediately after PCI discovery so
    // slow controller resets (~60 ms) overlap with NVMe, ESP, SMP, catalog, and first-frame paint.
    let early_xhci_none = xhci::begin_init(devices);
    if !early_xhci_none {
        xhci::step_init_pre_frame(boot_info.pml4_phys_addr);
    }
    nvme::init(
        boot_info.pml4_phys_addr,
        devices,
        extended.map_or([0; 16], |b| b.esp_guid),
    );
    trace.mark("nvme");
    if !early_xhci_none {
        xhci::step_init_pre_frame(boot_info.pml4_phys_addr);
    }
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
    if !early_xhci_none {
        xhci::step_init_pre_frame(boot_info.pml4_phys_addr);
    }

    let worker_mask = AtomicU64::new(0);
    let t0 = cpu::now_nanos();
    for _ in 0..200 {
        smp::parallel_run(smp::physical_cores(), &|wid, _total| {
            worker_mask.fetch_or(1u64 << wid, Ordering::Relaxed);
        });
    }
    let barrier_ns = cpu::now_nanos().saturating_sub(t0) / 200;
    kprintln!(
        "[smp] 200 barriers across {} physical cores ({} logical): {} ns/barrier (mask={:#x})",
        smp::physical_cores(),
        smp::online_cores(),
        barrier_ns,
        worker_mask.load(Ordering::Relaxed)
    );

    trace.mark("barriers");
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
    }
    trace.mark("catalog");
    if !early_xhci_none {
        xhci::step_init_pre_frame(boot_info.pml4_phys_addr);
    }
    // The ESP and its application manifests use NVMe directly. Only a
    // configured boot, an external app or diagnostics need other devices
    // before the first desktop pass. Apply a requested air gap immediately.
    let model_cfg = fat32::read_file("/esp/EFI/cranos/MODEL.CFG", 1025).ok();
    let configured_backend = model_cfg
        .as_deref()
        .and_then(|bytes| cranos_runtime::boot_profile::parse_model_cfg_ref(bytes).ok())
        .map(|(_, profile)| profile.backend);
    let zero_block_plan = cranos_runtime::boot_profile::resolve_zero_block_boot_plan(
        cranos_runtime::boot_profile::ZeroBlockBootInputs {
            diagnostics,
            has_external_app: external_app.is_some(),
            has_preloaded_model: boot_info.model_phys_addr != 0 && boot_info.model_size != 0,
            has_model_cfg: model_cfg.is_some(),
            configured_backend,
            airgap_mode: boot_info.airgap_mode != 0,
            has_supported_gpu: nvgpu::has_supported_gpu(),
            is_hypervisor: power::snapshot().is_hypervisor,
            gpu_already_ready: nvgpu::is_ready(),
        },
    );
    net::record_zero_block_boot_plan(zero_block_plan);
    let mut startup = startup::Startup::new(zero_block_plan.scan_models_at_boot, early_xhci_none);
    if zero_block_plan.drain_startup_before_desktop {
        startup.drain(boot_info, &mut trace);
    }
    let xhci_ctrls = xhci::controller_count();
    let xhci_hids = xhci::hid_device_count();
    let ext4_vols = startup.ext4;
    let ntfs_vols = startup.ntfs;
    let discovered_models = core::mem::take(&mut startup.models);
    let selection = cranos_runtime::boot_profile::resolve_boot_config(
        boot_info.model_phys_addr != 0 && boot_info.model_size != 0,
        model_cfg.as_deref(),
        discovered_models.iter().map(|m| m.display_path()),
    );
    // Only diagnostic boots scan ZIM archives eagerly; ordinary and configured
    // boots spend 0 ms scanning archives until Kiwix or `/zim/*` is used.
    let defer_zims = !zero_block_plan.scan_zims_at_boot;
    let discovered_zims = if defer_zims || startup.pending() {
        Vec::new()
    } else {
        let t_zim = cpu::now_nanos();
        let list = zim::discover(false);
        net::record_boot_zim_scan_us(cpu::now_nanos().saturating_sub(t_zim) / 1_000);
        list
    };
    if diagnostics && ext4_vols > 0 {
        let list_ok = ext4::list_dir("/cranos").map(|v| v.len()).unwrap_or(0);
        let script_ok = cranscript::run_script(
            "fn sq(x) { return x * x; } let s = 0; let arr = zeros(3); for i in 1..5 { s += sq(i); } arr = push(arr, s); return arr[3];",
            None,
        )
        .map(|r| r.return_val == "30")
        .unwrap_or(false);
        if list_ok > 0 && script_ok {
            kprintln!(
                "[selftest] CranScript + list_files(/cranos)={} verified (hda={} net={} esp={} ntfs={})",
                list_ok,
                startup.audio,
                startup.network || net::is_ready(),
                esp_vols,
                ntfs_vols
            );
        }
    }
    if diagnostics && power::snapshot().is_hypervisor {
        let smart_s = nvme::smart_and_gpt_report();
        let err_s = nvme::error_log_report(None);
        let (mca_s, _, _) = forensics::mca_report();
        let (pcie_s, _) = forensics::pcie_audit_report();
        let smbios_s = forensics::smbios_report();
        let acpi_s = acpi::audit_tables_report();
        let grep_ok = ext4::grep_dir("/home", "utf8-test", 5)
            .map(|r| r.contains("utf8-test"))
            .unwrap_or(false);
        if smart_s.contains("SMART:")
            && smart_s.contains("Linux Data")
            && err_s.contains("Error Information Log")
            && mca_s.contains("MCA")
            && pcie_s.contains("PCIe Link Health")
            && smbios_s.contains("SMBIOS")
            && acpi_s.contains("checksum errors")
            && grep_ok
        {
            kprintln!(
                "[selftest] Rescue+Forensics verified (SMART+ErrLog+MCA+PCIe+SMBIOS+ACPI+grep)"
            );
        } else {
            kprintln!(
                "[selftest] Rescue detail: smart={} gpt={} err={} mca={} pcie={} smbios={} acpi={} grep={}",
                smart_s.contains("SMART:"),
                smart_s.contains("Linux Data"),
                err_s.contains("Error Information Log"),
                mca_s.contains("MCA"),
                pcie_s.contains("PCIe Link Health"),
                smbios_s.contains("SMBIOS"),
                acpi_s.contains("checksum errors"),
                grep_ok
            );
        }
    }
    fb::diag_strip(6, 0x0038_BDF8, 6);
    trace.mark("diagnostics");

    let ram_mib = mem_stats.total_bytes / (1024 * 1024);
    let arena_mib = mem_stats.model_arena_cap / (1024 * 1024);
    let max_seq_len = if ram_mib >= 49152 {
        16384
    } else if ram_mib >= 32768 {
        8192
    } else if ram_mib >= 8192 {
        4096
    } else {
        2048
    };

    // The session can rebuild its cache when compute moves between devices.
    let mut session: Option<LlmSession> = None;

    let simd_label = if feats.avx_vnni {
        String::from("AVX-VNNI + AVX2")
    } else if feats.avx2 && feats.fma {
        String::from("AVX2 + FMA")
    } else {
        String::from("SSE2")
    };

    let boot_ms = cpu::now_nanos() / 1_000_000;
    let mut sys = SystemSummary {
        cpu_brand: String::from(feats.brand_str()),
        logical_cores: smp::online_cores(),
        physical_cores: smp::physical_cores(),
        ram_mib,
        arena_mib,
        simd_label,
        huge_pages_1g: boot_info.has_1gib_pages != 0,
        barrier_ns,
        gop_res: format_dims_x(boot_info.fb.width, boot_info.fb.height),
        input_summary: startup.input_summary(),
        storage_summary: startup.storage_summary(),
        audio_summary: startup.audio_summary(),
        net_summary: if startup.pending() {
            String::from("Starting network")
        } else {
            net::summary_line()
        },
        link: net::desktop_link(),
        model_name: String::new(),
        model_detail: String::new(),
        has_model: false,
        is_looped: false,
        has_routecrack: false,
        has_tools: false,
        boot_ms,
    };
    apply_session_summary(&mut sys, session.as_ref());

    let ui_scale: f32 = if boot_info.fb.width >= 3000 {
        1.75
    } else {
        1.0
    };
    fb::set_scale(ui_scale);
    let logical_w = (boot_info.fb.width as f32) / ui_scale;
    let logical_h = (boot_info.fb.height as f32) / ui_scale;
    let shared = UiShared::new(
        sys,
        discovered_models,
        discovered_zims,
        xhci_hids,
        logical_w,
        logical_h,
        ext4_vols,
        ntfs_vols,
        esp_vols,
    );
    {
        let mut s = shared.borrow_mut();
        s.models_scanned = startup.models_scanned;
        s.thermal_pill = power::format_header_pill();
        s.airgap_mode = net::is_airgap();
        if !startup.pending() {
            startup::Startup::load_root(&mut s);
            local_time::find_zone();
            keyboard::find_layouts();
            disk_look::start();
        }
        s.desktop.clock_text = local_time::clock_text();
    }
    let shared_for_ui = Rc::clone(&shared);
    let mut hw_fb = Box::new(fb::Framebuffer::new(boot_info.fb));
    if let Some(app) = external_app {
        let cx = (boot_info.fb.width as f32) * 0.5;
        let cy = (boot_info.fb.height as f32) * 0.5;
        let moved = xhci_hids > 0;
        fb::register_live_fb(&mut hw_fb, cx as u32, cy as u32);
        run_external_app(app, &mut hw_fb, ui_scale, cx, cy, moved);
    }
    cranpose_services_host::install(logical_w, logical_h, ui_scale);
    // The library's own face follows, for the characters that Inter does not have.
    let ui_fonts = [
        cranos_shell::FONTS[0],
        cranos_shell::FONTS[1],
        cranos_shell::FONTS[2],
        cranpose_render_common::text_fonts::DEFAULT_FONT_BYTES,
    ];
    let mut ui = CranposeHost::new(
        boot_info.fb.width,
        boot_info.fb.height,
        ui_scale,
        SystemTheme::Dark,
        &ui_fonts,
        move || CranosApp(UiHandle(Rc::clone(&shared_for_ui))),
    );
    ui.set_work_area(desktop::TOP_BAR_H, desktop::DOCK_AREA_H);
    {
        let s_press = Rc::clone(&shared);
        ui.set_on_press(Box::new(move |level, button, screen_y| {
            // An open panel keeps the keyboard. It closes before the press goes to another
            // window, so the next key goes to this window too.
            let outside = match level {
                Some(level) => level == cranpose::WindowLevel::Normal,
                None => {
                    button == PointerButton::Primary
                        && screen_y >= desktop::TOP_BAR_H
                        && screen_y < logical_h - desktop::DOCK_AREA_H
                }
            };
            let mut s = s_press.borrow_mut();
            if outside && s.desktop.has_popover() {
                s.desktop.close_popovers();
                s.notify();
            }
        }));
    }
    #[cfg(feature = "desktop-demo")]
    let demo_ui: Option<demo_host::DemoSession> = None;
    let gpu_user_unloaded = false;

    let cursor_x = (boot_info.fb.width as f32) * 0.5;
    let cursor_y = (boot_info.fb.height as f32) * 0.5;
    let cursor_moved = xhci_hids > 0;
    let ring_field = desktop::InputTarget::None;
    let last_usb_ctrls = xhci_ctrls;
    let last_usb_hids = xhci_hids;
    let key_tracker = cranos_runtime::focus_contract::KeyRecipientTracker::new();
    let delete_held = false;
    let was_guest_target: Option<cranos_runtime::focus_contract::HostWindowId> = None;
    fb::register_live_fb(&mut hw_fb, cursor_x as u32, cursor_y as u32);
    trace.mark("ui");
    if diagnostics && power::snapshot().is_hypervisor {
        assert_eq!(
            std::env::var("CRANOS_UNSET_ENV_PROBE"),
            Err(std::env::VarError::NotPresent),
            "std::sys::env::hermit must be initialized before env queries"
        );
        assert_eq!(std::env::vars().count(), 0);
        let prim_ok = cranscript::run_script(
            "fb_begin(); clear(0x0A1020); fill_tri(10,10,80,20,40,90,0x38BDF8); raycast(1.5,1.5,0.0,'11111..11..11111',4,4,0,0,320,200); fb_present(); return audio_ready();",
            None,
        )
        .map(|r| r.drew_canvas && r.interactive_canvas && r.return_val == "true")
        .unwrap_or(false);
        if prim_ok {
            kprintln!("[selftest] 3D/canvas/HDA primitives verified");
        }
        run_cranpose_host_selftest(&mut hw_fb);
        #[cfg(feature = "wgpu-custom")]
        render_bench::log_default();
    }

    trace.mark("ui_tests");
    let mut cover = None;
    let (idle, dark) = (Idle::new(), false);
    sync_cover(
        &mut cover,
        &mut ui,
        &hw_fb,
        ui_scale,
        &ui_fonts,
        idle.is_dark(),
    );
    repaint_full_cranpose(
        cover.as_mut().map_or(&mut ui, lock_screen::Cover::host),
        &mut hw_fb,
        cursor_moved,
    );
    trace.mark("frame");
    if power::snapshot().is_hypervisor {
        kprintln!("[cranpose-host] desktop {}", ui.debug_summary());
    }
    let desktop_ready_ns = cpu::now_nanos();
    let desktop_ms = desktop_ready_ns / 1_000_000;
    net::record_desktop_interactive(desktop_ms);
    kprintln!("[DESKTOP_FRAME] boot_ms={}", desktop_ms);
    if !early_xhci_none {
        xhci::step_init_pre_frame(boot_info.pml4_phys_addr);
    }
    // Configured boot models respect the capability-based GPU startup policy: prewarm the shared
    // GPU service asynchronously on >= 16 GiB hosts with `gpu-service` assets, or initialize
    // bare-metal native GSP when low-RAM / Linux-free / explicit native-only mode selects it.
    let mut start_gpu = zero_block_plan.eager_gsp_init;
    if !start_gpu {
        let mut s = shared.borrow_mut();
        set_str_in_place(
            &mut s.gpu_status,
            effective_gpu_status_str(model_has_gpu(), gpu_bridge::desktop_status()),
        );
    }
    if !startup.pending() && start_gpu {
        let t_gsp = cpu::now_nanos();
        start_boot_gpu_by_policy(&shared, &mut ui, &mut hw_fb, cursor_moved);
        net::record_boot_gsp_init_us(cpu::now_nanos().saturating_sub(t_gsp) / 1_000);
        trace.mark("gpu");
        start_gpu = false;
    }
    let mut post_frame_ui_dirty = false;
    use cranos_runtime::boot_profile::BootModelPlan;
    let load_ctx = nvgpu_qwen4::effective_max_seq_len(max_seq_len);
    let boot_error = match selection {
        Ok(BootModelPlan::Manual) => None,
        Ok(BootModelPlan::Preloaded(profile)) => {
            if profile.backend != cranos_runtime::boot_profile::PreferredBackend::Cpu {
                let _ = ensure_gpu_compute_for_llm(&shared, &mut ui, &mut hw_fb, cursor_moved);
            }
            kprintln!(
                "[llm] Parsing preloaded GGUF '{}'",
                boot_info.model_name_str()
            );
            match unsafe {
                LlmSession::load_from_phys_with_profile(
                    boot_info.model_phys_addr,
                    boot_info.model_size,
                    load_ctx,
                    profile,
                )
            } {
                Ok(sess) => {
                    let mut s = shared.borrow_mut();
                    activate_session(&mut s, &sess, None, profile);
                    if profile.open_chat {
                        show_chat(&mut s);
                    }
                    session = Some(sess);
                    post_frame_ui_dirty = true;
                    None
                }
                Err(err) => Some(join2("Preloaded GGUF failed: ", err)),
            }
        }
        Ok(BootModelPlan::Discovered { index, profile }) => {
            model_loader::ActiveModelLoad::run_boot_to_completion(
                index,
                load_ctx,
                profile,
                &shared,
                &mut session,
                &mut ui,
                &mut hw_fb,
                cursor_moved,
            );
            shared.borrow().load_error.clone()
        }
        Err(err) => Some(String::from(err)),
    };
    let model_ok = boot_error.is_none();
    if let Some(err) = boot_error {
        net::record_boot_recovery(&err, err == "Model load cancelled");
        kprintln!("[MODEL_RECOVERY] {}", err);
        let mut s = shared.borrow_mut();
        s.load_error = Some(err);
        s.desktop.open_or_focus(desktop::AppId::Models);
        s.notify();
        post_frame_ui_dirty = true;
    }
    if post_frame_ui_dirty {
        repaint_full_cranpose(
            cover.as_mut().map_or(&mut ui, lock_screen::Cover::host),
            &mut hw_fb,
            cursor_moved,
        );
    }
    let certify_trial = update.is_some_and(|u| u.trial_boot == 1)
        && model_ok
        && boot_slots::mounted()
        && worker_mask.load(Ordering::Relaxed).count_ones() as usize == smp::physical_cores();
    let deferred = if startup.pending() {
        Some(startup)
    } else {
        net::enable_listeners();
        mark_ready(&mut trace, session.is_some());
        None
    };
    let initial_watchdog_secs = hw_watchdog::active_timeout_secs();
    if initial_watchdog_secs > 0 {
        kprintln!(
            "[watchdog] Unattended failsafe armed: {}s idle -> auto-reboot",
            initial_watchdog_secs
        );
        net::set_watchdog_left_s(initial_watchdog_secs);
    }

    let last_blink_ns = cpu::now_nanos();
    let last_stream_render_ns = cpu::now_nanos();
    let clock_scratch = String::with_capacity(32);
    let http_resp_scratch = String::with_capacity(2048);
    let last_net_check_ns = cpu::now_nanos();
    let watchdog_activity_ns = cpu::now_nanos();
    let active_model_load = model_loader::ActiveModelLoad::new();
    let gsp_autostart = gsp_autostart::GspAutoStart::new(desktop_ready_ns);
    // The panel of a restart on the screen.
    let (end_panels, ended_panels) = (Vec::new(), Vec::new());
    let last_ram_rev = cranscript::ram_files_rev();
    let last_wifi_rev = wifi::ui_revision();
    let last_windows_launch_rev = win_agent_host::pending_launch_revision();
    let last_temp_disk_rev = svm_uefi::temp_disk_revision();
    let last_display_inventory_epoch = gpu_bridge::display_inventory_epoch();
    let check_windows_notices = true;
    let last_net_rev = net::interfaces_revision();
    buttons::init();
    let brightness_key = None;
    let last_host_diag = if power::snapshot().is_hypervisor {
        ui.debug_summary()
    } else {
        String::new()
    };
    let api_req_seq = 0u64;
    let active_api: Option<ActiveApiStream> = None;
    let terminal_build: Option<tools::BuildReceipt> = None;
    let boot_autostart = BootAutostart::new(!diagnostics && external_app.is_none());
    let net_tasks = net_tasks::NetTasks::new();

    DesktopLoop {
        boot_info,
        trace,
        tsc_hz,
        tsc_source,
        pci_buses,
        max_seq_len,
        load_ctx,
        ui_scale,
        logical_w,
        logical_h,
        ui_fonts,
        shared,
        hw_fb,
        ui,
        #[cfg(feature = "desktop-demo")]
        demo_ui,
        session,
        defer_zims,
        gpu_user_unloaded,
        cursor_x,
        cursor_y,
        cursor_moved,
        ring_field,
        last_usb_ctrls,
        last_usb_hids,
        key_tracker,
        delete_held,
        was_guest_target,
        cover,
        idle,
        dark,
        start_gpu,
        certify_trial,
        deferred,
        last_blink_ns,
        last_stream_render_ns,
        clock_scratch,
        http_resp_scratch,
        last_net_check_ns,
        watchdog_activity_ns,
        active_model_load,
        gsp_autostart,
        end_panels,
        ended_panels,
        last_ram_rev,
        last_wifi_rev,
        last_windows_launch_rev,
        last_temp_disk_rev,
        last_display_inventory_epoch,
        check_windows_notices,
        last_net_rev,
        brightness_key,
        last_host_diag,
        api_req_seq,
        active_api,
        terminal_build,
        boot_autostart,
        net_tasks,
    }
}
