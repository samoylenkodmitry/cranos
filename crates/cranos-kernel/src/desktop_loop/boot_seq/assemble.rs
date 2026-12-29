use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::boot_profile::{
    ZeroBlockBootInputs, parse_model_cfg_ref, resolve_boot_config, resolve_zero_block_boot_plan,
};
use cranos_runtime::focus_contract::{HostWindowId, KeyRecipientTracker};
use cranos_runtime::idle::Idle;

#[cfg(feature = "desktop-demo")]
use crate::demo_host;
use crate::desktop_host::{repaint_full_cranpose, sync_cover};
use crate::desktop_llm::ActiveApiStream;
use crate::desktop_nav::BootAutostart;
use crate::{
    KernelMainAfterStd, boot_slots, buttons, cpu, cranscript, desktop, fat32, fb, gpu_bridge,
    gsp_autostart, hw_watchdog, kprintln, lock_screen, model_loader, net, net_tasks, nvgpu, power,
    smp, startup, svm_uefi, tools, wifi, win_agent_host, xhci, zim,
};

use super::super::{DesktopLoop, mark_ready};
use super::diagnostics::{run_storage_and_rescue_selftests, run_ui_and_env_selftests};
use super::early::{
    PlatformInputs, init_platform, install_panic_hook, parse_boot_info,
    run_candidate_guest_if_active,
};
use super::post_frame::{BootModelInputs, BootModelOutcome, load_boot_model_and_gpu};
use super::ui_stage::{DesktopReady, DesktopSpec, init_desktop};

pub(in crate::desktop_loop) fn init(ctx: KernelMainAfterStd) -> DesktopLoop {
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
    let has_external_app = external_app.is_some();
    let (boot_info, extended, update) = parse_boot_info(boot_info_ptr, has_update);

    run_candidate_guest_if_active(boot_info, &mem_stats);
    install_panic_hook();

    let platform = init_platform(
        PlatformInputs {
            boot_info,
            extended,
            update,
            roots,
            feats: &feats,
            tsc_hz,
            mem_stats: &mem_stats,
            trial_watchdog_secs,
        },
        &mut trace,
    );

    // The ESP and its application manifests use NVMe directly. Only a
    // configured boot, an external app or diagnostics need other devices
    // before the first desktop pass. Apply a requested air gap immediately.
    let model_cfg = fat32::read_file("/esp/EFI/cranos/MODEL.CFG", 1025).ok();
    let configured_backend = model_cfg
        .as_deref()
        .and_then(|bytes| parse_model_cfg_ref(bytes).ok())
        .map(|(_, profile)| profile.backend);
    let zero_block_plan = resolve_zero_block_boot_plan(ZeroBlockBootInputs {
        diagnostics: platform.diagnostics,
        has_external_app,
        has_preloaded_model: boot_info.model_phys_addr != 0 && boot_info.model_size != 0,
        has_model_cfg: model_cfg.is_some(),
        configured_backend,
        airgap_mode: boot_info.airgap_mode != 0,
        has_supported_gpu: nvgpu::has_supported_gpu(),
        is_hypervisor: power::snapshot().is_hypervisor,
        gpu_already_ready: nvgpu::is_ready(),
    });
    net::record_zero_block_boot_plan(zero_block_plan);
    let mut startup = startup::Startup::new(
        zero_block_plan.scan_models_at_boot,
        platform.early_xhci_none,
    );
    if zero_block_plan.drain_startup_before_desktop {
        startup.drain(boot_info, &mut trace);
    }
    let xhci_ctrls = xhci::controller_count();
    let xhci_hids = xhci::hid_device_count();
    let discovered_models = core::mem::take(&mut startup.models);
    let selection = resolve_boot_config(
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
    run_storage_and_rescue_selftests(platform.diagnostics, &startup, platform.esp_vols);
    fb::diag_strip(6, 0x0038_BDF8, 6);
    trace.mark("diagnostics");

    let DesktopReady {
        max_seq_len,
        ui_scale,
        ui_fonts,
        shared,
        mut hw_fb,
        mut ui,
        cursor_x,
        cursor_y,
        cursor_moved,
    } = init_desktop(DesktopSpec {
        boot_info,
        feats: &feats,
        mem_stats: &mem_stats,
        barrier_ns: platform.barrier_ns,
        startup: &startup,
        discovered_models,
        discovered_zims,
        xhci_hids,
        esp_vols: platform.esp_vols,
        external_app,
    });
    trace.mark("ui");
    run_ui_and_env_selftests(platform.diagnostics, &mut hw_fb);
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

    let BootModelOutcome {
        start_gpu,
        session,
        model_ok,
    } = load_boot_model_and_gpu(BootModelInputs {
        boot_info,
        early_xhci_none: platform.early_xhci_none,
        eager_gsp_init: zero_block_plan.eager_gsp_init,
        startup_pending: startup.pending(),
        max_seq_len,
        selection,
        shared: &shared,
        ui: &mut ui,
        hw_fb: &mut hw_fb,
        cover: &mut cover,
        cursor_moved,
        trace: &mut trace,
    });

    let certify_trial = update.is_some_and(|u| u.trial_boot == 1)
        && model_ok
        && boot_slots::mounted()
        && platform.worker_mask.count_ones() as usize == smp::physical_cores();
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
    let boot_autostart = BootAutostart::new(!platform.diagnostics && !has_external_app);
    let net_tasks = net_tasks::NetTasks::new();
    #[cfg(feature = "desktop-demo")]
    let demo_ui: Option<demo_host::DemoSession> = None;

    DesktopLoop {
        boot_info,
        trace,
        tsc_hz,
        tsc_source,
        pci_buses: platform.pci_buses,
        max_seq_len,
        ui_scale,
        ui_fonts,
        shared,
        hw_fb,
        ui,
        #[cfg(feature = "desktop-demo")]
        demo_ui,
        session,
        defer_zims,
        gpu_user_unloaded: false,
        cursor_x,
        cursor_y,
        cursor_moved,
        ring_field: desktop::InputTarget::None,
        last_usb_ctrls: xhci_ctrls,
        last_usb_hids: xhci_hids,
        key_tracker: KeyRecipientTracker::new(),
        delete_held: false,
        was_guest_target: Option::<HostWindowId>::None,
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
