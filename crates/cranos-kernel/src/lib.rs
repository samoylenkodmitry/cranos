#![no_main]

extern crate alloc;

mod acpi;
mod adb;
mod ahci;
mod app_catalog_policy;
mod app_installer;
mod app_registry;
mod app_views;
mod app_watchdog_policy;
mod app_window;
mod applications;
mod audio;
mod audio_router_status;
mod battery;
mod battery_power_policy;
mod blk_channel;
mod block;
mod bluetooth_device_policy;
mod boot_budget;
mod boot_driver_guard;
mod boot_slots;
mod boot_trace;
mod brightness;
mod build_graph;
mod build_job;
mod build_service;
mod builder_volumes;
mod buttons;
mod capability_broker;
mod capture_pipeline;
mod card_test;
mod chunk_reader;
mod chunk_writer;
mod clipboard;
mod color_management_policy;
mod compiled_shaders;
mod compiler_differential;
mod compose_rt;
mod config_backup_policy;
mod container_mount_policy;
mod container_net_firewall;
mod controller_input_policy;
mod core_tls;
mod cow_snapshot_pool;
mod cpu;
mod cpu_topology_policy;
mod crandesk_app;
mod crangram_app;
mod cranpose_host;
mod cranpose_platform;
pub mod cranpose_services_host;
mod cranscript;
mod cranvr_ui;
mod crash_log;
mod ddc_bootstrap;
#[cfg(feature = "desktop-demo")]
mod demo_host;
mod desktop;
mod desktop_apps;
mod desktop_bridge;
mod dev_acceptance;
mod dev_loop;
mod disk_look;
mod disk_space;
mod display_text_policy;
mod display_topology;
mod dnd_transfer_policy;
mod dock_ui;
mod documents;
mod driver_host;
mod driver_service;
mod elf_loader;
mod elf_loader_policy;
mod elf_store;
pub mod embedded_apps;
mod ended_programs;
mod exfat;
mod ext4;
mod fat32;
mod fb;
mod fields;
mod file_claim;
mod file_ops;
mod files_ui;
mod flight_recorder;
mod forensics;
mod frame_pacer;
mod gdt;
mod gpu_bridge;
mod gpu_compositor;
mod gpu_driver_sdk;
mod gpu_fault_recovery;
mod gpu_hal;
mod gpu_queue_arbiter;
mod gpu_status;
mod gpu_vas_host;
mod gsp_autostart;
mod guest_clock;
mod guest_requests;
mod guest_room;
mod guest_volume;
mod hda;
mod home_mark;
mod hw_watchdog;
mod hwids;
mod i2c_hid;
mod idt;
mod input;
mod input_device_policy;
mod intents;
mod interactive;
mod io_qos_scheduler;
mod iommu;
mod iso9660;
mod kept_cards;
mod keyboard;
mod kvm;
mod lan_discovery_policy;
mod last_save;
mod launcher;
mod links;
mod live_window;
mod llm_agent_sandbox;
mod llm_runtime_policy;
mod llm_session;
mod llm_worker;
mod local_time;
mod lock_screen;
mod maintenance_sched_policy;
mod measured_boot_policy;
mod media_codec_arbiter;
mod media_session_policy;
mod mem;
mod memory_check;
mod memory_pressure_policy;
mod model_loader;
mod model_stream;
mod native;
mod net;
mod net_driver_sdk;
mod net_route_policy;
mod net_tasks;
mod notices;
mod notification_dnd_policy;
mod npt;
mod ntfs;
mod nvgpu;
mod nvgpu_3d;
mod nvgpu_card;
mod nvgpu_dflash2;
mod nvgpu_exec;
mod nvgpu_llm;
mod nvgpu_qwen4;
mod nvgpu_qwen4_cache;
mod nvgpu_ui;
pub(crate) use cranos_nv::{
    kernels as nvgpu_kernels, qwen4_b_kernels as nvgpu_qwen4_b_kernels,
    qwen4_v2_kernels as nvgpu_qwen4_v2_kernels, shaders_3d as nvgpu_3d_shaders,
    ui_kernels as nvgpu_ui_kernels,
};
mod nvme;
mod nvme_health_policy;
mod old_memory;
mod open_wait;
mod openai;
mod own_core;
mod package_update_policy;
mod pal;
mod pass_time;
mod pci;
mod pci_passthrough;
mod perf_profiler_policy;
mod persist;
mod power;
mod prepare;
mod print_spool_policy;
mod private_volume;
mod proc_macro_sandbox;
mod process;
mod program_icons;
mod ps2;
mod read_later;
mod remote_access_policy;
mod remote_window;
#[cfg(feature = "wgpu-custom")]
mod render_bench;
mod resource_quota;
mod ring0;
mod ring3_core_services;
mod ring3_ui_host;
mod ring3_vmm;
mod s3_device_policy;
mod s3_sleep;
mod sandbox;
mod screen_share_portal;
mod search_index;
mod secret_vault_policy;
mod serial;
mod service_supervisor;
mod services;
mod session_end;
mod session_idle_policy;
mod shader_compiler_ring3;
mod shader_pack_store;
mod shell_ui;
mod smp;
mod smp_selftest;
mod snapshot_retention_policy;
mod spare_work;
mod start_reads;
mod startup;
mod sticks;
mod storage_bridge;
mod storage_driver_sdk;
mod store_key;
mod svm;
mod svm_mmio;
mod svm_smp;
mod svm_uefi;
mod sync;
mod system_config;
mod system_tray;
mod system_ui;
mod tasks;
mod time_sync_policy;
mod tls;
mod toolchain;
mod toolchain_bootstrap;
mod tools;
mod tools_look;
mod trash_retention_policy;
mod triage_look;
mod ui;
mod ui_kit;
mod unsaved_files;
mod url_scheme_router;
mod usb_device_policy;
mod usb_serial;
mod vfs_ro;
mod virtio_gpu;
mod vm_snapshot_host;
mod vm_snapshot_store;
mod vmm_profiles;
mod volume_health_status;
mod vr_bench;
mod vr_captures;
mod vr_games;
mod vr_host;
mod vr_menu;
mod vr_runtime;
mod vr_spatial_workspace;
mod vr_stream_policy;
mod vram_arbiter;
mod vtx;
mod vulkan_host;
pub mod warm_handoff;
mod warm_handoff_quiesce;
mod web;
#[cfg(feature = "wgpu-custom")]
mod wgpu_custom;
#[cfg(feature = "wgpu-custom")]
mod wgpu_host;
mod wifi;
mod win_agent_host;
mod work_state;
mod worker;
mod workspace_window_policy;
mod xapian;
mod xhci;
mod zim;
mod zygote_bridge;

use alloc::rc::Rc;
use core::arch::asm;
use std::sync::atomic::{AtomicU64, Ordering};

use cranos_boot_info::{BOOT_INFO_MAGIC, BootInfo};
use cranos_runtime::acpi_events::Event;
use cranos_runtime::idle::Idle;
use cranos_runtime::kernel_core_loop_hotpath::{
    ScreenControlJsonView, SessionSummaryView, write_cranscript_ok_json_into,
    write_input_summary_into, write_json_err_into, write_json_err_strict_into,
    write_json_ok_message_into, write_llm_finished_meta_into, write_llm_stream_meta_into,
    write_llm_thinking_meta_into, write_screen_control_json_into, write_session_model_detail_into,
    write_session_model_name_into, write_tool_outcome_json_into,
};
use cranos_runtime::kernel_lib_npt_pass2_hotpath::{
    FaultInfoView, SandboxErrorView, SandboxFaultView, StackPanicBuf, compute_sse_max_hold,
    compute_sse_safe_emit_end, find_stop_sequence_incremental, format_panic_banner_into,
    write_sandbox_error_debug_into,
};
use cranos_runtime::kernel_lib_spine_hotpath::{
    format_apply_display_toast, format_audio_toast, format_bare_json_error, format_clipboard_sent,
    format_dims_x, format_editor_ai_prompt, format_pcap_headers, format_prefix_u64,
    format_ram_target, format_saved_ram_toast, format_triage_llm_prompt, format_u64_wrapped,
    join_parts, join2, join3, parse_app_install_cancel_json, parse_display_set_mode_json,
    parse_vm_snapshot_capture_json, parse_vm_snapshot_restore_json, parse_vm_uefi_boot_json,
    parse_vr_launch_game_json, sanitize_hk_app_id, write_app_install_cancel_ok_json_into,
    write_asm_output_into, write_display_set_mode_ok_json_into, write_join2_into,
    write_json_debug_error_into, write_saved_default_status_into, write_script_output_into,
    write_u64_wrapped_into,
};
#[cfg(feature = "desktop-demo")]
use cranos_runtime::kernel_lib_spine_hotpath::{
    write_demo_mode_err_json_into, write_demo_mode_ok_json_into,
};
use cranos_runtime::session_end::{Goal, Origin};
use cranos_runtime::tool_json_hotpath::extract_json_str_cow;
use cranpose_app_shell::RootId;
use cranpose_services::SystemTheme;

use crate::cranpose_host::{
    CranposeHost, KeyEventType, Modifiers, PointerButton, WHEEL_PX_PER_NOTCH,
};

use crate::input::{InputEvent, KeyCode};
use crate::llm_session::{LlmSession, PerfMetrics, SessionPhase};
use crate::ui::{ChatMessage, CranosApp, SystemSummary, UiAction, UiHandle, UiShared};

pub(crate) const VERSION: &str = concat!(
    env!("CARGO_PKG_VERSION_MAJOR"),
    ".",
    env!("CARGO_PKG_VERSION_MINOR")
);
pub(crate) const RELEASE: &str = concat!(
    "CranOS v",
    env!("CARGO_PKG_VERSION_MAJOR"),
    ".",
    env!("CARGO_PKG_VERSION_MINOR")
);

/// Generic entrypoint allowing an external Cranpose application crate to boot
/// directly on bare-metal CranOS without linking into the desktop shell crate.
pub struct ExternalApp {
    pub name: &'static str,
    pub fonts: &'static [&'static [u8]],
    pub shader_pack: Option<&'static [u8]>,
    pub prefer_gpu: bool,
    pub content: fn(),
}

/// Boots the CranOS bare-metal kernel, optionally running `external_app` fullscreen
/// through Cranpose's native `AppShell` (`CranposeWgpuHost` on supported GPU, or CPU `CranposeHost`).
pub fn boot(boot_info_ptr: u64, external_app: Option<ExternalApp>) -> ! {
    kernel_main(
        boot_info_ptr,
        external_app,
        boot_trace::Trace::new(0, 0, 0),
        false,
        None,
    )
}

/// Entry from the standard loader. Legacy launchers still use `boot`.
pub fn boot_desktop(
    boot_info_ptr: u64,
    tag: u64,
    loader: u64,
    exit: u64,
    roots: Option<[u8; 8]>,
) -> ! {
    kernel_main(
        boot_info_ptr,
        None,
        boot_trace::Trace::new(tag, loader, exit),
        tag == cranos_boot_info::timing::TIMING_V2,
        roots,
    )
}

trait InteractiveHost {
    fn set_modifiers(&mut self, modifiers: Modifiers);
    fn modifiers(&self) -> Modifiers;
    fn pointer_move(&mut self, x: f32, y: f32) -> bool;
    fn pointer_button(&mut self, button: PointerButton, pressed: bool) -> bool;
    fn pointer_wheel(&mut self, dx: f32, dy: f32, uptime_ms: u64) -> bool;
    fn key_event(&mut self, key: KeyCode, shortcut: KeyCode, event_type: KeyEventType) -> bool;
}

impl InteractiveHost for CranposeHost {
    fn set_modifiers(&mut self, modifiers: Modifiers) {
        CranposeHost::set_modifiers(self, modifiers);
    }
    fn modifiers(&self) -> Modifiers {
        CranposeHost::modifiers(self)
    }
    fn pointer_move(&mut self, x: f32, y: f32) -> bool {
        CranposeHost::pointer_move(self, x, y)
    }
    fn pointer_button(&mut self, button: PointerButton, pressed: bool) -> bool {
        CranposeHost::pointer_button(self, button, pressed)
    }
    fn pointer_wheel(&mut self, dx: f32, dy: f32, uptime_ms: u64) -> bool {
        CranposeHost::pointer_wheel(self, dx, dy, uptime_ms)
    }
    fn key_event(&mut self, key: KeyCode, shortcut: KeyCode, event_type: KeyEventType) -> bool {
        CranposeHost::key_event(self, key, shortcut, event_type)
    }
}

#[cfg(feature = "desktop-demo")]
impl InteractiveHost for demo_host::DemoSession {
    fn set_modifiers(&mut self, modifiers: Modifiers) {
        demo_host::DemoSession::set_modifiers(self, modifiers);
    }
    fn modifiers(&self) -> Modifiers {
        demo_host::DemoSession::modifiers(self)
    }
    fn pointer_move(&mut self, x: f32, y: f32) -> bool {
        demo_host::DemoSession::pointer_move(self, x, y)
    }
    fn pointer_button(&mut self, button: PointerButton, pressed: bool) -> bool {
        demo_host::DemoSession::pointer_button(self, button, pressed)
    }
    fn pointer_wheel(&mut self, dx: f32, dy: f32, uptime_ms: u64) -> bool {
        demo_host::DemoSession::pointer_wheel(self, dx, dy, uptime_ms)
    }
    fn key_event(&mut self, key: KeyCode, shortcut: KeyCode, event_type: KeyEventType) -> bool {
        demo_host::DemoSession::key_event(self, key, shortcut, event_type)
    }
}

#[cfg(feature = "wgpu-custom")]
impl InteractiveHost for wgpu_host::CranposeWgpuHost {
    fn set_modifiers(&mut self, modifiers: Modifiers) {
        wgpu_host::CranposeWgpuHost::set_modifiers(self, modifiers);
    }
    fn modifiers(&self) -> Modifiers {
        wgpu_host::CranposeWgpuHost::modifiers(self)
    }
    fn pointer_move(&mut self, x: f32, y: f32) -> bool {
        wgpu_host::CranposeWgpuHost::pointer_move(self, x, y)
    }
    fn pointer_button(&mut self, button: PointerButton, pressed: bool) -> bool {
        wgpu_host::CranposeWgpuHost::pointer_button(self, button, pressed)
    }
    fn pointer_wheel(&mut self, dx: f32, dy: f32, uptime_ms: u64) -> bool {
        wgpu_host::CranposeWgpuHost::pointer_wheel(self, dx, dy, uptime_ms)
    }
    fn key_event(&mut self, key: KeyCode, shortcut: KeyCode, event_type: KeyEventType) -> bool {
        wgpu_host::CranposeWgpuHost::key_event(self, key, shortcut, event_type)
    }
}

enum RoutedInput {
    Consumed(bool),
    WheelConsumed(bool),
    UnhandledKeyDown { key: KeyCode, ctrl: bool, alt: bool },
}

#[allow(clippy::too_many_arguments)]
fn route_host_input<H: InteractiveHost>(
    host: &mut H,
    keyed: &input::KeyedEvent,
    fb_w: u32,
    fb_h: u32,
    ui_scale: f32,
    cursor_x: &mut f32,
    cursor_y: &mut f32,
    cursor_moved: &mut bool,
    pointer_dirty: &mut bool,
) -> RoutedInput {
    match keyed.event {
        InputEvent::MouseMove { dx, dy } => {
            *cursor_x = (*cursor_x + dx as f32).clamp(0.0, (fb_w - 1) as f32);
            *cursor_y = (*cursor_y + dy as f32).clamp(0.0, (fb_h - 1) as f32);
            *cursor_moved = true;
            *pointer_dirty = true;
            RoutedInput::Consumed(false)
        }
        InputEvent::MouseAbs { x, y } => {
            *cursor_x = ((x as f32) / 32767.0) * (fb_w - 1) as f32;
            *cursor_y = ((y as f32) / 32767.0) * (fb_h - 1) as f32;
            *cursor_moved = true;
            *pointer_dirty = true;
            RoutedInput::Consumed(false)
        }
        InputEvent::MouseButton { button, pressed } => {
            let btn = match button {
                0 => PointerButton::Primary,
                1 => PointerButton::Secondary,
                _ => PointerButton::Middle,
            };
            *cursor_moved = true;
            let lx = *cursor_x / ui_scale;
            let ly = *cursor_y / ui_scale;
            if *pointer_dirty {
                fb::sync_live_cursor(*cursor_x as u32, *cursor_y as u32);
                let _ = host.pointer_move(lx, ly);
                *pointer_dirty = false;
            }
            if pressed {
                links::note_press();
            }
            let dirty = host.pointer_button(btn, pressed);
            RoutedInput::Consumed(dirty)
        }
        InputEvent::MouseWheel { delta } => {
            if *pointer_dirty {
                fb::sync_live_cursor(*cursor_x as u32, *cursor_y as u32);
                let _ = host.pointer_move(*cursor_x / ui_scale, *cursor_y / ui_scale);
                *pointer_dirty = false;
            }
            let dy = (delta as f32) * WHEEL_PX_PER_NOTCH;
            let uptime_ms = cpu::now_nanos() / 1_000_000;
            RoutedInput::WheelConsumed(host.pointer_wheel(0.0, dy, uptime_ms))
        }
        InputEvent::ModifiersChanged {
            shift,
            ctrl,
            alt,
            meta,
        } => {
            host.set_modifiers(Modifiers {
                shift,
                ctrl,
                alt,
                meta,
            });
            RoutedInput::Consumed(false)
        }
        InputEvent::KeyDown {
            key,
            shift,
            ctrl,
            alt,
        } => {
            let cur = host.modifiers();
            host.set_modifiers(Modifiers {
                shift,
                ctrl,
                alt,
                meta: cur.meta,
            });
            if host.key_event(key, keyed.shortcut(key), KeyEventType::KeyDown) {
                RoutedInput::Consumed(true)
            } else {
                RoutedInput::UnhandledKeyDown { key, ctrl, alt }
            }
        }
        InputEvent::KeyUp { key } => {
            RoutedInput::Consumed(host.key_event(key, keyed.shortcut(key), KeyEventType::KeyUp))
        }
    }
}

fn render_cranpose_frame(
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) -> bool {
    let painted = ui.tick_and_present(cpu::now_nanos(), hw_fb, false, show_cursor);
    if painted
        && ui
            .active_window_state()
            .is_some_and(live_window::is_dedicated_guest_window)
    {
        live_window::presented();
    }
    painted
}

fn sync_cover(
    cover: &mut Option<lock_screen::Cover>,
    ui: &mut CranposeHost,
    fb: &fb::Framebuffer,
    ui_scale: f32,
    fonts: &[&'static [u8]],
    dark: bool,
) -> bool {
    let shown = dark || lock_screen::is_shown();
    if shown == cover.is_some() {
        return false;
    }
    if shown {
        // A click that began on the desktop ends here. Events from before the lock reach nobody.
        for button in [
            PointerButton::Primary,
            PointerButton::Secondary,
            PointerButton::Middle,
        ] {
            ui.pointer_button(button, false);
        }
        while input::pop().is_some() {}
    }
    input::stop_repeat();
    keyboard::apply();
    *cover = shown.then(|| lock_screen::Cover::new((fb.width, fb.height), ui_scale, fonts, dark));
    ui.set_hidden(shown);
    true
}

fn run_sleep_request(shared: &shell_ui::Shared, idle: &mut Idle, fallback_lock_and_blank: bool) {
    {
        let mut s = shared.borrow_mut();
        s.desktop.close_popovers();
        s.notify();
    }
    if let Err(err) = s3_sleep::enter_s3() {
        kprintln!("[s3] Sleep refused: {}", err);
        if fallback_lock_and_blank {
            let _ = lock_screen::lock();
            idle.darken();
        }
        if !lock_screen::is_shown() {
            let mut s = shared.borrow_mut();
            s.desktop
                .show_toast(join2("Cannot sleep: ", &err), cpu::now_nanos());
            s.notify();
        }
    }
}

fn write_controls_json_into(out: &mut String, controls: &[cranpose_host::ScreenControl]) {
    out.clear();
    out.reserve(controls.len() * 160 + 24);
    out.push_str("{\"controls\":[");
    for (i, c) in controls.iter().enumerate() {
        let view = ScreenControlJsonView {
            window: &c.window,
            window_id: c.window_id,
            owner: &c.owner,
            label: &c.label,
            tag: &c.tag,
            x: c.x,
            y: c.y,
            w: c.w,
            h: c.h,
            clickable: c.clickable,
            enabled: c.enabled,
            selected: c.selected,
            toggled: c.toggled,
            focused: c.focused,
            reachable: c.reachable,
        };
        write_screen_control_json_into(out, i, &view);
    }
    out.push_str("]}\n");
}

fn send_json_err(scratch: &mut String, conn_idx: usize, status: &str, err: &str) {
    write_json_err_into(scratch, err);
    net::finish_http_response(conn_idx, status, "application/json", scratch.as_bytes());
}

fn send_json_ok_message(scratch: &mut String, conn_idx: usize, msg: &str) {
    write_json_ok_message_into(scratch, msg);
    net::finish_http_response(conn_idx, "200 OK", "application/json", scratch.as_bytes());
}

fn hold_live_canvas_until_input(hw_fb: &mut fb::Framebuffer) {
    let w = hw_fb.width as i64;
    let h = hw_fb.height as i64;
    let badge_w = 680i64.min(w);
    let badge_h = 38i64;
    let bx = (w - badge_w - 16).max(0);
    let by = (h - badge_h - 16).max(0);
    fb::canvas_rect(bx, by, badge_w, badge_h, 0x0F172A);
    fb::canvas_rect(bx, by, badge_w, 3, 0x38BDF8);
    fb::canvas_text(
        bx + 14,
        by + 13,
        "LIVE CANVAS | PRESS ANY KEY OR CLICK TO RETURN",
        0xF8FAFC,
        2,
    );
    let _ = fb::take_canvas_dirty();

    // Drain any stale pre-canvas keystrokes/clicks first so the canvas stays visible.
    ps2::poll();
    xhci::poll();
    i2c_hid::poll();
    input::poll_serial();
    while input::pop().is_some() {}

    loop {
        ps2::poll();
        xhci::poll();
        i2c_hid::poll();
        input::poll_serial();
        let polled_ns = cpu::now_nanos();
        net::poll();
        vr_host::poll();
        crandesk_app::poll();
        let mut exit = false;
        while let Some(keyed) = input::pop_key(polled_ns) {
            match keyed.event {
                // The key that opened the picture can still be down.
                InputEvent::KeyDown { .. } if keyed.repeat => {}
                InputEvent::KeyDown { .. } | InputEvent::MouseButton { pressed: true, .. } => {
                    exit = true;
                }
                _ => {}
            }
        }
        if exit {
            break;
        }
        power::tick(false);
        if net::arm_rx_irq_for_idle() {
            smp::idle_wait_tick();
            net::on_idle_wake();
        }
    }
}

fn repaint_full_cranpose(
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) -> bool {
    ui.tick_and_present(cpu::now_nanos(), hw_fb, true, show_cursor)
}

fn run_cranpose_host_selftest(hw_fb: &mut fb::Framebuffer) {
    use core::cell::{Cell, RefCell};
    use cranpose::{
        LocalWindowState, WindowConfig, WindowModifierExt, WindowResizeDirection, WindowState,
        prelude::*, rememberScrollState, rememberWindowState, rememberWindowStateAt,
    };
    use cranpose_core::MutableState;
    use cranpose_ui::Point;

    let bg_rgb = (12u8, 60u8, 96u8);
    let events = Rc::new(RefCell::new(Vec::<&'static str>::new()));
    let moved = Rc::new(Cell::new((0.0f32, 0.0f32)));
    let resized = Rc::new(Cell::new((0.0f32, 0.0f32)));
    let closed = Rc::new(Cell::new(false));
    let presented_seen = Rc::new(Cell::new(false));
    let last_screen_pos = Rc::new(Cell::new(None::<Point>));
    let v_scroll = Rc::new(Cell::new(None::<ScrollState>));
    let h_scroll = Rc::new(Cell::new(None::<ScrollState>));
    let main_vis_cell = Rc::new(Cell::new(None::<MutableState<bool>>));
    let pane_det_cell = Rc::new(Cell::new(None::<MutableState<bool>>));
    let pane_cnt_cell = Rc::new(Cell::new(None::<MutableState<i32>>));
    let decor_state_cell = Rc::new(Cell::new(None::<WindowState>));

    let ev_r = Rc::clone(&events);
    let mv_r = Rc::clone(&moved);
    let rs_r = Rc::clone(&resized);
    let cl_r = Rc::clone(&closed);
    let pr_r = Rc::clone(&presented_seen);
    let sp_r = Rc::clone(&last_screen_pos);
    let vs_r = Rc::clone(&v_scroll);
    let hs_r = Rc::clone(&h_scroll);
    let mv_vis_r = Rc::clone(&main_vis_cell);
    let pd_r = Rc::clone(&pane_det_cell);
    let pc_r = Rc::clone(&pane_cnt_cell);
    let ds_r = Rc::clone(&decor_state_cell);
    let mut host = CranposeHost::new(
        hw_fb.width,
        hw_fb.height,
        1.0,
        SystemTheme::Dark,
        &[],
        move || {
            let ev_p = Rc::clone(&ev_r);
            Box(
                Modifier::empty()
                    .fill_max_size()
                    .background(Color::from_rgb_u8(bg_rgb.0, bg_rgb.1, bg_rgb.2))
                    .pointer_input((), move |scope| {
                        let ev_p = Rc::clone(&ev_p);
                        async move {
                            scope
                                .await_pointer_event_scope(|a| async move {
                                    loop {
                                        match a.await_pointer_event().await.kind {
                                            PointerEventKind::Enter => {
                                                ev_p.borrow_mut().push("p:in")
                                            }
                                            PointerEventKind::Exit => {
                                                ev_p.borrow_mut().push("p:out")
                                            }
                                            _ => {}
                                        }
                                    }
                                })
                                .await;
                        }
                    }),
                BoxSpec::default(),
                || {},
            );

            let main_state = rememberWindowStateAt(360.0, 80.0, 260.0, 200.0);
            let main_vis = cranpose::rememberMutableStateOf(|| true);
            mv_vis_r.set(Some(main_vis));
            let main_size = main_state.size();
            let mv_c = Rc::clone(&mv_r);
            let rs_c = Rc::clone(&rs_r);
            let ev_w = Rc::clone(&ev_r);
            let pr_c = Rc::clone(&pr_r);
            let sp_c = Rc::clone(&sp_r);
            let vs_c = Rc::clone(&vs_r);
            let hs_c = Rc::clone(&hs_r);
            let cfg = WindowConfig::borderless_for_state("STMain", main_state)
                .with_transparent(true)
                .with_shadow(false)
                .with_resizable(true)
                .with_visible(main_vis.get())
                .on_moved(move |x, y| mv_c.set((x, y)))
                .on_resized(move |w, h| rs_c.set((w, h)));
            Column(
                Modifier::empty()
                    .window(cfg)
                    .size_points(main_size.width, main_size.height),
                ColumnSpec::default(),
                move || {
                    if LocalWindowState::current().is_some_and(WindowState::presented) {
                        pr_c.set(true);
                    }
                    let e0 = Rc::clone(&ev_w);
                    let e1 = Rc::clone(&ev_w);
                    let eh = Rc::clone(&ev_w);
                    let sp_in = Rc::clone(&sp_c);
                    Row(
                        Modifier::empty().fill_max_width().height(32.0),
                        RowSpec::default(),
                        move || {
                            // Leave local (0..16, 0..32) unpainted to verify transparent clear alpha.
                            Box(
                                Modifier::empty().size_points(16.0, 32.0),
                                BoxSpec::default(),
                                || {},
                            );
                            let e0 = Rc::clone(&e0);
                            let e1 = Rc::clone(&e1);
                            let eh = Rc::clone(&eh);
                            let sp_in = Rc::clone(&sp_in);
                            Box(
                                Modifier::empty()
                                    .weight(1.0)
                                    .height(32.0)
                                    .background(Color::from_rgb_u8(20, 30, 50))
                                    .window_drag_area(
                                        move || e0.borrow_mut().push("d:start"),
                                        move || e1.borrow_mut().push("d:end"),
                                    )
                                    .pointer_input((), move |scope| {
                                        let eh = Rc::clone(&eh);
                                        let sp_in = Rc::clone(&sp_in);
                                        async move {
                                            scope
                                                .await_pointer_event_scope(|a| async move {
                                                    loop {
                                                        let ev = a.await_pointer_event().await;
                                                        if let Some(sp) = ev.screen_position {
                                                            sp_in.set(Some(sp));
                                                        }
                                                        match ev.kind {
                                                            PointerEventKind::Enter => {
                                                                eh.borrow_mut().push("w:in");
                                                            }
                                                            PointerEventKind::Exit => {
                                                                eh.borrow_mut().push("w:out");
                                                            }
                                                            _ => {}
                                                        }
                                                    }
                                                })
                                                .await;
                                        }
                                    }),
                                BoxSpec::default(),
                                || {},
                            );
                        },
                    );
                    let vs = rememberScrollState!(0.0);
                    let hs = rememberScrollState!(0.0);
                    vs_c.set(Some(vs));
                    hs_c.set(Some(hs));
                    Box(
                        Modifier::empty()
                            .fill_max_width()
                            .weight(1.0)
                            .background(Color::from_rgb_u8(20, 30, 50)),
                        BoxSpec::default(),
                        move || {
                            cranpose_ui::widgets::PopupHost(move || {
                                Row(
                                    Modifier::empty()
                                        .fill_max_size()
                                        .horizontal_scroll(hs, false),
                                    RowSpec::default(),
                                    move || {
                                        Column(
                                            Modifier::empty()
                                                .width(600.0)
                                                .fill_max_height()
                                                .vertical_scroll(vs, false),
                                            ColumnSpec::default(),
                                            || {
                                                Box(
                                                    Modifier::empty().size_points(600.0, 500.0),
                                                    BoxSpec::default(),
                                                    || {},
                                                );
                                            },
                                        );
                                    },
                                );
                            });
                        },
                    );
                    Box(
                        Modifier::empty()
                            .fill_max_width()
                            .height(28.0)
                            .background(Color::from_rgb_u8(24, 36, 58))
                            .window_resize_area(WindowResizeDirection::SouthEast),
                        BoxSpec::default(),
                        || {},
                    );
                },
            );

            let pane_detached = cranpose::rememberMutableStateOf(|| false);
            pd_r.set(Some(pane_detached));
            let pane_state = rememberWindowStateAt(740.0, 120.0, 140.0, 90.0);
            let mut pane_mod = Modifier::empty();
            if pane_detached.get() {
                pane_mod =
                    pane_mod.window(WindowConfig::borderless_for_state("STPane", pane_state));
            }
            let pc_c = Rc::clone(&pc_r);
            Box(
                pane_mod.size_points(140.0, 90.0),
                BoxSpec::default(),
                move || {
                    let c = cranpose::rememberMutableStateOf(|| 0i32);
                    pc_c.set(Some(c));
                },
            );

            let decor_open = cranpose::rememberMutableStateOf(|| true);
            if decor_open.get() {
                let decor_state = rememberWindowState(200.0, 120.0);
                ds_r.set(Some(decor_state));
                let cl_c = Rc::clone(&cl_r);
                let dcfg = WindowConfig::new_for_state("STDecor", decor_state).on_close_requested(
                    move || {
                        cl_c.set(true);
                        decor_open.set(false);
                    },
                );
                Box(
                    Modifier::empty()
                        .window(dcfg)
                        .size_points(200.0, 120.0)
                        .background(Color::from_rgb_u8(30, 44, 70)),
                    BoxSpec::default(),
                    || {},
                );
            }
        },
    );

    let t0 = cpu::now_nanos();
    let _ = host.tick_and_present(t0, hw_fb, true, false);
    let initial_count = host.window_count();
    let corner_rgb = hw_fb.shadow_rgb(364, 84);
    let decor_pos = decor_state_cell
        .get()
        .and_then(WindowState::position_non_reactive);

    // Move Primary -> STMain drag area, record screen_position, drag (+50, +40) to (410, 120).
    let _ = host.pointer_move(20.0, 20.0);
    let _ = host.pointer_move(400.0, 96.0);
    let sp_before = last_screen_pos.get();
    let _ = host.pointer_button(PointerButton::Primary, true);
    let _ = host.pointer_move(450.0, 136.0);
    let _ = host.pointer_button(PointerButton::Primary, false);
    let _ = host.tick_and_present(t0 + 16_000_000, hw_fb, false, false);
    let _ = host.pointer_move(460.0, 136.0);
    let sp_after = last_screen_pos.get();

    // Resize STMain via window_resize_area(SouthEast) (at 410, 120, size 260x200).
    let _ = host.pointer_move(540.0, 306.0);
    let _ = host.pointer_button(PointerButton::Primary, true);
    let _ = host.pointer_move(600.0, 356.0);
    let _ = host.pointer_button(PointerButton::Primary, false);
    let _ = host.tick_and_present(t0 + 32_000_000, hw_fb, false, false);

    // Vertical scroll + Alt+wheel horizontal scroll inside STMain PopupHost content area.
    let _ = host.pointer_move(500.0, 220.0);
    let v_ok = host.pointer_wheel(0.0, -WHEEL_PX_PER_NOTCH, 48);
    host.set_modifiers(Modifiers {
        alt: true,
        ..Modifiers::default()
    });
    let h_ok = host.pointer_wheel(0.0, -WHEEL_PX_PER_NOTCH, 64);
    host.set_modifiers(Modifiers::default());
    let _ = host.tick_and_present(t0 + 200_000_000, hw_fb, false, false);

    // Dynamic tear-off and re-dock preserving remembered state across Modifier::window toggle.
    if let Some(cnt) = pane_cnt_cell.get() {
        cnt.set(42);
    }
    if let Some(det) = pane_det_cell.get() {
        det.set(true);
    }
    let _ = host.tick_and_present(t0 + 216_000_000, hw_fb, false, false);
    let tearoff_count = host.window_count();
    let tearoff_val = pane_cnt_cell.get().map_or(-1, |c| c.get_non_reactive());
    if let Some(det) = pane_det_cell.get() {
        det.set(false);
    }
    let _ = host.tick_and_present(t0 + 232_000_000, hw_fb, false, false);
    let redock_count = host.window_count();
    let redock_val = pane_cnt_cell.get().map_or(-1, |c| c.get_non_reactive());

    // Hiding the focused/hovered window evicts focus and hover; showing it restores active root.
    let _ = host.pointer_move(460.0, 136.0);
    let _ = host.pointer_button(PointerButton::Primary, true);
    let _ = host.pointer_button(PointerButton::Primary, false);
    let _ = host.tick_and_present(t0 + 248_000_000, hw_fb, false, false);
    let focused_root = host.active_root();
    let focused_ok = focused_root != RootId::Primary && host.hovered_root() == focused_root;
    if let Some(vis) = main_vis_cell.get() {
        vis.set(false);
    }
    let _ = host.tick_and_present(t0 + 264_000_000, hw_fb, false, false);
    let hidden_evicted = host.active_root() != focused_root && host.hovered_root() != focused_root;
    if let Some(vis) = main_vis_cell.get() {
        vis.set(true);
    }
    let _ = host.tick_and_present(t0 + 280_000_000, hw_fb, false, false);
    let shown_restored = host.active_root() == focused_root;

    // Leave STMain onto Primary, then click unpositioned STDecor's host close button.
    let _ = host.pointer_move(460.0, 136.0);
    let _ = host.pointer_move(10.0, 10.0);
    if let Some(dp) = decor_pos {
        let _ = host.pointer_move(dp.x + 192.0, dp.y + 12.0);
        let _ = host.pointer_button(PointerButton::Primary, true);
        let _ = host.pointer_button(PointerButton::Primary, false);
        let _ = host.tick_and_present(t0 + 296_000_000, hw_fb, false, false);
    }

    let evs = events.borrow();
    let v_val = v_scroll.get().map_or(0.0, |s| s.value_non_reactive());
    let h_val = h_scroll.get().map_or(0.0, |s| s.value_non_reactive());
    let final_count = host.window_count();
    let alpha_ok = corner_rgb == bg_rgb;
    let screen_pos_ok =
        sp_before == Some(Point::new(400.0, 96.0)) && sp_after == Some(Point::new(460.0, 136.0));
    let tearoff_ok =
        tearoff_count == 3 && tearoff_val == 42 && redock_count == 2 && redock_val == 42;
    let vis_ok = focused_ok && hidden_evicted && shown_restored;
    let ok = initial_count == 2
        && final_count == 1
        && alpha_ok
        && presented_seen.get()
        && screen_pos_ok
        && decor_pos.is_some()
        && moved.get() == (410.0, 120.0)
        && resized.get() == (320.0, 250.0)
        && v_ok
        && v_val > 0.0
        && h_ok
        && h_val > 0.0
        && tearoff_ok
        && vis_ok
        && closed.get()
        && evs.contains(&"p:in")
        && evs.contains(&"p:out")
        && evs.contains(&"w:in")
        && evs.contains(&"w:out")
        && evs.contains(&"d:start")
        && evs.contains(&"d:end");
    kprintln!(
        "[selftest] cranpose_window_host ok={} count={}->{} alpha={:?}=={:?} presented={} sp=({:?}->{:?}) decor_pos={:?} tearoff=({}:{}->{}:{}) vis=({},{},{}) moved={:?} resized={:?} vscroll=({},{:.1}) hscroll=({},{:.1}) decor_closed={} events={:?}",
        ok,
        initial_count,
        final_count,
        corner_rgb,
        bg_rgb,
        presented_seen.get(),
        sp_before,
        sp_after,
        decor_pos,
        tearoff_count,
        tearoff_val,
        redock_count,
        redock_val,
        focused_ok,
        hidden_evicted,
        shown_restored,
        moved.get(),
        resized.get(),
        v_ok,
        v_val,
        h_ok,
        h_val,
        closed.get(),
        *evs,
    );
}

fn apply_session_summary(sys: &mut SystemSummary, session: Option<&LlmSession>) {
    match session {
        Some(s) => {
            let (experts_used, experts_total) = if s.is_moe() { s.experts_info() } else { (0, 0) };
            let view = SessionSummaryView {
                model_name: s.model_name(),
                model_arch: s.model_arch(),
                model_size_mib: s.model_size_mib(),
                parse_ms: s.parse_ms,
                backend: s.backend(),
                is_moe: s.is_moe(),
                physical_layers: s.physical_layers(),
                logical_layers: s.logical_layers(),
                experts_used,
                experts_total,
                worker_count: s.worker_count(),
                decode_worker_count: s.decode_worker_count(),
            };
            write_session_model_detail_into(&mut sys.model_detail, &view);
            write_session_model_name_into(&mut sys.model_name, s.model_name(), s.model_size_mib());
            sys.has_model = true;
            sys.is_looped = s.is_looped();
            sys.has_routecrack = s.has_routecrack();
            sys.has_tools = s.supports_tools();
        }
        None => {
            sys.model_name.clear();
            sys.model_name.push_str("No Model Loaded");
            sys.model_detail.clear();
            sys.model_detail
                .push_str("Open Models and load one of the models on the disks.");
            sys.has_model = false;
            sys.is_looped = false;
            sys.has_routecrack = false;
            sys.has_tools = false;
        }
    }
}

fn model_has_gpu() -> bool {
    nvgpu::is_ready() || nvgpu_exec::is_shared_compute_ready()
}

fn effective_gpu_status_str(model_has_gpu: bool, venus_gpu: gpu_status::GpuStatus) -> &'static str {
    if model_has_gpu {
        "Runs on the graphics card"
    } else if matches!(venus_gpu, gpu_status::GpuStatus::Starting) {
        "The graphics card starts"
    } else if matches!(venus_gpu, gpu_status::GpuStatus::Venus(0)) {
        "Shared graphics card ready"
    } else if !matches!(
        venus_gpu,
        gpu_status::GpuStatus::Idle | gpu_status::GpuStatus::Failed
    ) {
        "An app uses the graphics card"
    } else if nvgpu::has_supported_gpu() {
        "The graphics card is free"
    } else {
        "Runs on the processor"
    }
}

fn effective_gpu_status(model_has_gpu: bool, venus_gpu: gpu_status::GpuStatus) -> String {
    String::from(effective_gpu_status_str(model_has_gpu, venus_gpu))
}

fn set_str_in_place(dst: &mut String, src: &str) {
    if dst != src {
        dst.clear();
        dst.push_str(src);
    }
}

fn init_gpu_and_update_ui(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
    record_error: bool,
) -> bool {
    if nvgpu::is_ready() {
        return true;
    }
    if iommu::is_gpu_assigned() {
        let mut s = shared.borrow_mut();
        s.gpu_ready = false;
        set_str_in_place(
            &mut s.gpu_status,
            effective_gpu_status_str(false, gpu_bridge::desktop_status()),
        );
        if record_error {
            let msg = cranos_runtime::user_message::gpu_busy_notice();
            s.desktop.show_toast(msg.clone(), cpu::now_nanos());
            s.load_error = Some(msg);
        }
        s.notify();
        return false;
    }
    {
        let mut s = shared.borrow_mut();
        set_str_in_place(&mut s.gpu_status, "The graphics card starts");
        s.notify();
    }
    render_cranpose_frame(ui, hw_fb, show_cursor);
    let ok = match nvgpu::init_gsp() {
        Ok(msg) => {
            #[cfg(feature = "wgpu-custom")]
            crate::wgpu_custom::reset_gr_fault();
            kprintln!("[nvgpu] {}", msg);
            let mut s = shared.borrow_mut();
            s.gpu_ready = true;
            set_str_in_place(
                &mut s.gpu_status,
                effective_gpu_status_str(true, gpu_bridge::desktop_status()),
            );
            s.load_error = None;
            s.notify();
            true
        }
        Err(e) => {
            kprintln!("[nvgpu] init skipped/failed: {}", e);
            let mut s = shared.borrow_mut();
            s.gpu_ready = false;
            let next_status = if record_error {
                "The graphics card did not start"
            } else {
                effective_gpu_status_str(false, gpu_bridge::desktop_status())
            };
            set_str_in_place(&mut s.gpu_status, next_status);
            if record_error {
                s.desktop.show_toast(
                    join2(
                        "The graphics card did not start. The processor does its work: ",
                        &e,
                    ),
                    cpu::now_nanos(),
                );
                s.load_error = Some(e);
            }
            s.notify();
            false
        }
    };
    render_cranpose_frame(ui, hw_fb, show_cursor);
    ok
}

fn start_boot_gpu_by_policy(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) {
    match gsp_autostart::preferred_startup_mode_sync() {
        cranos_runtime::gpu_startup_policy::GpuStartupMode::SharedGpuService => {
            if !gpu_bridge::prewarm_service_if_idle() && !iommu::is_gpu_assigned() {
                init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, false);
            }
        }
        cranos_runtime::gpu_startup_policy::GpuStartupMode::NativeGsp => {
            init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, false);
        }
        cranos_runtime::gpu_startup_policy::GpuStartupMode::None => {}
    }
}

fn ensure_gpu_compute_for_llm(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) -> bool {
    use cranos_runtime::gpu_startup_policy::{
        ModelLoadGpuAction, ModelLoadGpuInputs, SHARED_GPU_SERVICE_READY_TIMEOUT_NS,
        evaluate_model_load_gpu, select_gpu_startup_mode,
    };

    if model_has_gpu() {
        return true;
    }
    if power::snapshot().is_hypervisor || !nvgpu::has_supported_gpu() {
        return false;
    }
    let image_avail = gsp_autostart::probe_gpu_service_assets_sync();
    let capabilities = gsp_autostart::host_capabilities(image_avail);
    vram_arbiter::set_startup_gpu_mode(select_gpu_startup_mode(&capabilities));
    let inputs = ModelLoadGpuInputs {
        capabilities,
        requested_backend: cranos_runtime::boot_profile::PreferredBackend::Auto,
        compute_already_ready: false,
        native_gsp_ready: nvgpu::is_ready(),
        iommu_gpu_assigned: iommu::is_gpu_assigned(),
        direct_gpu_active: gpu_bridge::is_direct_gpu_active(),
        shared_service: gsp_autostart::current_shared_service_state(),
        shared_card_unsupported: nvgpu_card::is_shared_card_unsupported(),
    };
    let action = evaluate_model_load_gpu(&inputs);
    match action {
        ModelLoadGpuAction::CpuOnly => false,
        ModelLoadGpuAction::UseExistingCompute => true,
        ModelLoadGpuAction::AttachSharedCard
        | ModelLoadGpuAction::StartSharedServiceAndAttach
        | ModelLoadGpuAction::WaitSharedServiceAndAttach => {
            if matches!(action, ModelLoadGpuAction::StartSharedServiceAndAttach) {
                let _ = gpu_bridge::prewarm_service_if_idle();
            }
            let deadline = cpu::now_nanos().saturating_add(SHARED_GPU_SERVICE_READY_TIMEOUT_NS);
            while !gpu_bridge::is_card_service_ready()
                && matches!(
                    gpu_bridge::desktop_status(),
                    gpu_status::GpuStatus::Starting
                )
                && cpu::now_nanos() < deadline
            {
                cpu::poll_rate();
                nvme::background::poll();
                let _ = tools::poll_guest();
                cpu::busy_wait_us(500);
            }
            if gpu_bridge::is_card_service_ready() && !nvgpu_card::is_shared_card_unsupported() {
                let ready = nvgpu_exec::try_attach_shared_compute();
                kprintln!("[llm] shared gpu-service compute attached: ready={ready}");
                let mut s = shared.borrow_mut();
                s.gpu_ready = ready;
                set_str_in_place(
                    &mut s.gpu_status,
                    effective_gpu_status_str(ready, gpu_bridge::desktop_status()),
                );
                if !ready {
                    s.desktop.show_toast(
                        cranos_runtime::user_message::gpu_busy_notice(),
                        cpu::now_nanos(),
                    );
                }
                s.notify();
                return ready;
            }
            if !iommu::is_gpu_assigned() {
                return init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, true);
            }
            false
        }
        ModelLoadGpuAction::InitNativeGsp => {
            init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, true)
        }
        ModelLoadGpuAction::StopIdleServiceThenInitNativeGsp => {
            if iommu::is_gpu_assigned() {
                match gpu_bridge::stop_idle_service(false) {
                    Ok(true) => {
                        let deadline = cpu::now_nanos().saturating_add(2_500_000_000);
                        while iommu::is_gpu_assigned() && cpu::now_nanos() < deadline {
                            let _ = tools::poll_guest();
                            cpu::busy_wait_us(500);
                        }
                    }
                    Err(reason) => {
                        let ready = nvgpu_exec::try_attach_shared_compute();
                        kprintln!(
                            "[llm] keeping the graphics service: {reason}. The model shares the card: {ready}"
                        );
                        let mut s = shared.borrow_mut();
                        s.gpu_ready = ready;
                        set_str_in_place(
                            &mut s.gpu_status,
                            effective_gpu_status_str(ready, gpu_bridge::desktop_status()),
                        );
                        if !ready {
                            s.desktop.show_toast(
                                cranos_runtime::user_message::gpu_busy_notice(),
                                cpu::now_nanos(),
                            );
                        }
                        s.notify();
                        return ready;
                    }
                    Ok(false) => {}
                }
            }
            init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, true)
        }
    }
}

#[cfg(feature = "desktop-demo")]
#[allow(clippy::too_many_arguments)]
fn open_demo_session(
    width: u32,
    height: u32,
    ui_scale: f32,
    tab: Option<&str>,
    gpu: bool,
    hw_fb: &mut fb::Framebuffer,
    cursor_x: f32,
    cursor_y: f32,
    cursor_moved: bool,
) -> Result<demo_host::DemoSession, String> {
    let mut session = demo_host::DemoSession::open(width, height, ui_scale, tab, gpu)?;
    match session {
        demo_host::DemoSession::Cpu(ref mut demo_host) => {
            repaint_full_cranpose(demo_host, hw_fb, cursor_moved);
        }
        #[cfg(feature = "wgpu-custom")]
        demo_host::DemoSession::Gpu(_) => {
            if cursor_moved {
                hw_fb.draw_cursor_direct(cursor_x as u32, cursor_y as u32, true);
            }
        }
    }
    #[cfg(not(feature = "wgpu-custom"))]
    let _ = (cursor_x, cursor_y);
    Ok(session)
}

#[cfg(feature = "desktop-demo")]
fn close_demo_session(
    demo_ui: &mut Option<demo_host::DemoSession>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    cursor_moved: bool,
) {
    *demo_ui = None;
    demo_host::stop_audio();
    #[cfg(feature = "wgpu-custom")]
    hw_fb.reset_cursor_drawn();
    repaint_full_cranpose(ui, hw_fb, cursor_moved);
}

fn activate_session(
    s: &mut UiShared,
    sess: &LlmSession,
    idx: Option<usize>,
    profile: cranos_runtime::boot_profile::BootProfile,
) {
    apply_session_summary(&mut s.sys, Some(sess));
    net::set_active_model(Some(sess));
    vram_arbiter::set_llm_loaded(true);
    s.active_model_idx = idx;
    s.loading_progress = None;
    s.load_error = None;
    if let Some(thinking) = profile.thinking {
        s.thinking = thinking;
    }
    s.tools_enabled = match profile.tools {
        Some(want) => want && sess.supports_tools(),
        None => sess.supports_tools(),
    };
    s.loopcd_label = "OFF";
    s.messages.clear();
    s.perf = PerfMetrics::default();
    s.phase = SessionPhase::Idle;
    s.scroll_to_top();
    s.pin_to_bottom = true;
    s.thermal_pill = power::format_header_pill();
    let (backend, reason) = sess.inference().current();
    let ready_ms = cpu::now_nanos() / 1_000_000;
    net::record_model_ready(ready_ms, s.tools_enabled);
    kprintln!(
        "[MODEL_READY] boot_ms={} model='{}' backend={} tools={} fallback_reason={}",
        ready_ms,
        sess.model_name(),
        backend,
        s.tools_enabled,
        reason.unwrap_or("none")
    );
    if s.tools_enabled {
        kprintln!("[TOOLS_READY] boot_ms={}", ready_ms);
    }
    s.notify();
}

fn show_chat(s: &mut UiShared) {
    s.desktop.close(desktop::AppId::Models);
    s.desktop.open_or_focus(desktop::AppId::Chat);
    s.notify();
}

#[derive(PartialEq)]
enum KeyReader {
    Window,
    Cranpose,
    Nobody,
}

fn takes_repeat(s: &ui::UiShared, key: KeyCode) -> bool {
    match key {
        KeyCode::Enter => s.desktop.active_input == desktop::InputTarget::EditorBody,
        KeyCode::Char(' ') => !cranpose_ui::keyboard_focus_visible(),
        _ => true,
    }
}

fn key_reader(ui: &CranposeHost, s: &ui::UiShared, key: KeyCode) -> KeyReader {
    if cranpose_ui::keyboard_focus_visible() {
        return KeyReader::Cranpose;
    }
    let input = s.desktop.active_input;
    let typing = input != desktop::InputTarget::None;
    let presses = matches!(key, KeyCode::Enter | KeyCode::Char(' '));
    if s.desktop.has_popover() {
        return match (presses, typing) {
            (false, _) => KeyReader::Cranpose,
            (true, true) => KeyReader::Window,
            (true, false) => KeyReader::Nobody,
        };
    }
    // Programs of the person draw in this window. They read their own keys.
    if s.desktop.is_focused(desktop::AppId::ComposeApp) {
        return KeyReader::Cranpose;
    }
    let in_front = |id| {
        ui.active_window_state()
            .is_some_and(|state| desktop_apps::is_builtin_window_state(id, state))
    };
    let reads = match key {
        KeyCode::Tab => input == desktop::InputTarget::EditorBody,
        KeyCode::Up | KeyCode::Down if s.desktop.is_focused(desktop::AppId::Files) => true,
        _ => presses || typing,
    };
    if reads && s.desktop.focused().is_some_and(in_front) {
        KeyReader::Window
    } else {
        KeyReader::Cranpose
    }
}

fn is_builtin_window(
    id: desktop::AppId,
    title: &str,
    state: Option<cranpose::WindowState>,
) -> bool {
    if let Some(st) = state {
        if desktop_apps::is_builtin_window_state(id, st) {
            return true;
        }
        if desktop_apps::builtin_window_state(id).is_some()
            || applications::owns_window_state(st)
            || live_window::v2_host_id_for_state(st).is_some()
        {
            return false;
        }
    }
    title == id.title()
}

fn raise_builtin_window(ui: &mut CranposeHost, id: desktop::AppId) -> bool {
    ui.raise_window_matching(|title, state| is_builtin_window(id, title, state))
}

fn open_builtin_window(
    ui: &mut CranposeHost,
    shared: &Rc<core::cell::RefCell<ui::UiShared>>,
    id: desktop::AppId,
) {
    let opened = {
        let mut s = shared.borrow_mut();
        let opened = s.desktop.open_or_focus(id);
        s.notify();
        opened
    };
    if opened {
        let _ = raise_builtin_window(ui, id);
    }
}

fn open_containers(ui: &mut CranposeHost, shared: &Rc<core::cell::RefCell<ui::UiShared>>) {
    live_window::show_containers();
    {
        let mut s = shared.borrow_mut();
        s.desktop.bring_to_front(desktop::AppId::Guest);
        s.notify();
    }
    let _ = raise_builtin_window(ui, desktop::AppId::Guest);
}

fn focus_running_program(
    ui: &mut CranposeHost,
    shared: &Rc<core::cell::RefCell<ui::UiShared>>,
    idx: usize,
    saved: bool,
) -> bool {
    if let Some(window) = live_window::window_of_program_mode(idx, saved) {
        let mut s = shared.borrow_mut();
        s.desktop.launcher = None;
        s.actions.push(UiAction::FocusV2Window(window));
        s.notify();
        return true;
    }
    if let Some(binding) = live_window::running_binding_for_app_mode(idx, saved)
        && live_window::focus_live_surface(binding)
    {
        open_builtin_window(ui, shared, desktop::AppId::Guest);
        return true;
    }
    false
}

fn start_triage_llm_diagnosis(
    shared: &Rc<core::cell::RefCell<ui::UiShared>>,
    session: &mut Option<LlmSession>,
    report: &str,
) {
    if session.as_ref().is_some_and(LlmSession::is_busy) || session.is_none() {
        return;
    }
    let prompt = format_triage_llm_prompt(report);
    let max_tok = shared.borrow().max_gen_tokens;
    start_prompt(shared, session, prompt, true, false, max_tok);
}

fn refresh_app_open_state(shared: &Rc<core::cell::RefCell<ui::UiShared>>, id: desktop::AppId) {
    if id == desktop::AppId::Triage {
        let tab = shared.borrow().system_tab;
        if tab == system_ui::SystemTab::Triage && shared.borrow().triage_report.is_empty() {
            triage_look::start_if_idle();
        }
        disk_look::start();
        let (outputs, vdisps) = if tab == system_ui::SystemTab::Displays {
            (
                Some(gpu_bridge::display_outputs_snapshot().map(Rc::new)),
                Some(Rc::new(vr_host::virtual_displays_summary())),
            )
        } else {
            (None, None)
        };
        let mut s = shared.borrow_mut();
        if let Some(outputs) = outputs {
            s.display_outputs = outputs;
        }
        if let Some(vdisps) = vdisps {
            s.virtual_displays = vdisps;
        }
    } else if id == desktop::AppId::CranVr {
        let menu = Rc::new(vr_host::local_menu_snapshot());
        shared.borrow_mut().vr_menu = menu;
    }
}

struct BootAutostart {
    pending: Vec<cranos_runtime::system_config::BootApp>,
    scratch: Vec<cranos_runtime::system_config::BootApp>,
    net_deadline_ns: Option<u64>,
    prewarmed_gpu: bool,
    prepare_linux: bool,
}

impl BootAutostart {
    fn new(enabled: bool) -> Self {
        Self {
            pending: if enabled {
                system_config::boot_apps()
            } else {
                Vec::new()
            },
            scratch: Vec::new(),
            net_deadline_ns: None,
            prewarmed_gpu: false,
            prepare_linux: enabled,
        }
    }

    fn is_done(&self) -> bool {
        self.prepare_linux && self.pending.is_empty()
    }

    fn has_pending_gpu_app(&self) -> bool {
        !self.pending.is_empty()
    }

    fn poll(
        &mut self,
        shared: &Rc<core::cell::RefCell<ui::UiShared>>,
        ui: &mut CranposeHost,
    ) -> bool {
        // The first launch of any app can use the same guest, even after a power-off.
        // Check again after installation when the catalog was empty at startup.
        if self.prepare_linux {
            storage_bridge::start_early();
            svm::linux_base::poll();
            svm_uefi::windows_base::poll();
        }
        if self.pending.is_empty() {
            return false;
        }
        let now = cpu::now_nanos();
        let deadline = *self
            .net_deadline_ns
            .get_or_insert(now.saturating_add(20_000_000_000));
        let catalog = live_window::catalog();
        if !self.prewarmed_gpu && !net::is_airgap() {
            let needs_venus = self.pending.iter().any(|app| {
                matches!(app, cranos_runtime::system_config::BootApp::Container(key)
                if catalog.iter().any(|e| {
                    cranos_runtime::system_config::container_key(e) == *key
                        && e.render == Some(cranos_runtime::render::Backend::Venus)
                }))
            });
            if needs_venus {
                self.prewarmed_gpu = true;
                gpu_bridge::prewarm_service_if_idle();
            }
        }
        self.scratch.clear();
        core::mem::swap(&mut self.pending, &mut self.scratch);
        let mut triggered_render = false;
        // The saved memory of a program needs the password first. A container without one starts behind the lock.
        let locked = store_key::state() == store_key::State::Locked;
        let waits = |app: &cranos_runtime::system_config::BootApp| match app {
            cranos_runtime::system_config::BootApp::Builtin(_) => false,
            cranos_runtime::system_config::BootApp::App(_) => true,
            cranos_runtime::system_config::BootApp::Container(key) => {
                let mut own = catalog
                    .iter()
                    .filter(|e| cranos_runtime::system_config::container_key(e) == *key);
                own.any(|entry| {
                    entry.keep_memory
                        && vm_snapshot_store::may_have_slot(&session_end::memory_name(entry))
                })
            }
        };
        for app in self.scratch.drain(..) {
            if locked && waits(&app) {
                self.pending.push(app);
                continue;
            }
            match app {
                cranos_runtime::system_config::BootApp::Builtin(b) => {
                    let Some(id) = desktop::AppId::from_builtin_boot_app(b) else {
                        shared.borrow_mut().actions.push(UiAction::OpenAppInstaller);
                        continue;
                    };
                    refresh_app_open_state(shared, id);
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.open_or_focus(id);
                        s.notify();
                    }
                    let _ = raise_builtin_window(ui, id);
                    kprintln!(
                        "[autostart] Opened built-in app {} at {}ms",
                        b.id(),
                        now / 1_000_000
                    );
                    triggered_render = true;
                }
                cranos_runtime::system_config::BootApp::Container(key) => {
                    let Some(index) = catalog
                        .iter()
                        .position(|e| cranos_runtime::system_config::container_key(e) == key)
                    else {
                        kprintln!(
                            "[autostart] Container '{}' not found in LINUX.CFG; skipping",
                            key
                        );
                        continue;
                    };
                    if live_window::is_app_running(index) {
                        continue;
                    }
                    let entry = &catalog[index];
                    if entry.web || entry.vr_grant.is_some() {
                        if net::is_airgap() {
                            let msg = join3("Autostart '", &entry.label, "' skipped: air-gap mode");
                            kprintln!("[autostart] {msg}");
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(msg, now);
                            s.notify();
                            continue;
                        }
                        if !net::guest::can_open(entry.web, entry.vr_grant) {
                            if now < deadline {
                                self.pending
                                    .push(cranos_runtime::system_config::BootApp::Container(key));
                                continue;
                            }
                            let msg = join3(
                                "Autostart '",
                                &entry.label,
                                "' skipped: network unavailable",
                            );
                            kprintln!("[autostart] {msg}");
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(msg, now);
                            s.notify();
                            continue;
                        }
                    }
                    let temporary = system_config::default_temporary(entry);
                    let res = tools::start_guest(Some(index), temporary);
                    if res.starts_with("error:") {
                        kprintln!("[autostart] Container '{}' failed: {res}", entry.label);
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(
                            cranos_runtime::user_message::app_launch_failure(&entry.label, &res),
                            now,
                        );
                        s.notify();
                    } else {
                        kprintln!(
                            "[autostart] Started container '{}' ({}, {}) at {}ms",
                            entry.label,
                            if temporary { "temporary" } else { "saved" },
                            res,
                            now / 1_000_000
                        );
                        open_builtin_window(ui, shared, desktop::AppId::Guest);
                        triggered_render = true;
                    }
                }
                cranos_runtime::system_config::BootApp::App(app_id) => {
                    match crate::app_registry::launch_app(&app_id, None, shared) {
                        Ok(msg) => {
                            kprintln!("[autostart] {msg} at {}ms", now / 1_000_000);
                            triggered_render = true;
                        }
                        Err(err) => {
                            kprintln!("[autostart] App '{app_id}' failed: {err}");
                        }
                    }
                }
            }
        }
        triggered_render
    }
}

struct ActiveApiStream {
    conn_idx: usize,
    req_id: String,
    req_seq: u64,
    created: u64,
    model: String,
    stream: bool,
    include_usage: bool,
    return_token_ids: bool,
    external_tools: bool,
    max_stop_hold: usize,
    stop: Vec<String>,
    prompt_tokens: usize,
    cached_tokens: usize,
    raw_text: String,
    emitted_bytes: usize,
    tool_calls: Vec<openai::EmittedToolCall>,
    sent_tc_count: usize,
}

fn unload_active_model_async(
    source: &str,
    gsp_autostart: &mut gsp_autostart::GspAutoStart,
    active_model_load: &mut model_loader::ActiveModelLoad,
    session: &mut Option<LlmSession>,
    active_api: &mut Option<ActiveApiStream>,
    shared: &Rc<core::cell::RefCell<UiShared>>,
) {
    gsp_autostart.cancel_pending("user_unloaded");
    active_model_load.cancel(shared, "Model load cancelled");
    let t_drop0 = cpu::now_nanos();
    let had_session = if let Some(mut sess) = session.take() {
        sess.stop();
        if let Some(api) = active_api.take() {
            finish_active_api(api, &mut sess);
        }
        drop(sess);
        true
    } else {
        false
    };
    let gpu_drop_us = cpu::now_nanos().saturating_sub(t_drop0) / 1_000;
    let should_release = had_session
        || mem::is_model_arena_release_pending()
        || nvgpu_exec::is_shared_compute_ready()
        || nvgpu_exec::is_shared_compute_lost()
        || !gpu_bridge::is_card_link_closed();
    if should_release {
        let mut timing = mem::begin_release_model_arena();
        timing.gpu_drop_us = gpu_drop_us;
        if had_session {
            vram_arbiter::set_llm_loaded(false);
            net::set_active_model(None);
            net::record_model_unloaded();
        }
        kprintln!(
            "[llm] unload timing ({source}): gpu_drop_us={} win_close_us={} arena_us={} deferred={}",
            timing.gpu_drop_us,
            timing.win_close_us,
            timing.arena_us,
            timing.deferred
        );
        if had_session {
            kprintln!(
                "[llm] {source} unloaded active model (arena_deferred={})",
                timing.deferred
            );
        }
    }
    if nvgpu::is_ready() {
        let _ = nvgpu::unload_gsp();
    }
    let mut s = shared.borrow_mut();
    apply_session_summary(&mut s.sys, None);
    s.active_model_idx = None;
    let gpu_ready = model_has_gpu();
    s.gpu_ready = gpu_ready;
    set_str_in_place(
        &mut s.gpu_status,
        effective_gpu_status_str(gpu_ready, gpu_bridge::desktop_status()),
    );
    s.messages.clear();
    s.draft.clear();
    s.perf = PerfMetrics::default();
    s.phase = SessionPhase::Idle;
    s.desktop.open_or_focus(desktop::AppId::Models);
    s.notify();
}

fn finish_active_api(mut api: ActiveApiStream, sess: &mut LlmSession) {
    for tc in sess.drain_emitted_tool_calls() {
        api.tool_calls.push(tc);
    }
    let usage = openai::UsageStats {
        prompt_tokens: api.prompt_tokens,
        cached_tokens: api.cached_tokens,
        completion_tokens: sess.metrics.tokens_generated,
    };
    if api.stream {
        let tail = &api.raw_text[api.emitted_bytes..];
        let (vis_owned, extra_calls) = if api.external_tools {
            let (vis, calls) =
                openai::extract_inline_tool_calls(tail, api.req_seq, api.tool_calls.len());
            (Some(vis), calls)
        } else {
            (None, Vec::new())
        };
        let vis_tail = vis_owned.as_deref().unwrap_or(tail);
        if !vis_tail.is_empty() {
            let ev =
                openai::format_sse_content_chunk(&api.req_id, api.created, &api.model, vis_tail);
            net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
        }
        api.tool_calls.extend(extra_calls);
        while api.sent_tc_count < api.tool_calls.len() {
            let ev = openai::format_sse_tool_call_chunk(
                &api.req_id,
                api.created,
                &api.model,
                api.sent_tc_count,
                &api.tool_calls[api.sent_tc_count],
            );
            net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
            api.sent_tc_count += 1;
        }
        let fr = if !api.tool_calls.is_empty() {
            "tool_calls"
        } else if sess.ended_by_length() {
            "length"
        } else {
            "stop"
        };
        let done_ev = openai::format_sse_done(
            &api.req_id,
            api.created,
            &api.model,
            fr,
            api.include_usage.then_some(usage),
        );
        net::push_api_sse_chunk(api.conn_idx, done_ev.as_bytes());
        net::finish_api_sse(api.conn_idx);
    } else {
        let (vis_owned, extra_calls) = if api.external_tools {
            let (vis, calls) =
                openai::extract_inline_tool_calls(&api.raw_text, api.req_seq, api.tool_calls.len());
            (Some(vis), calls)
        } else {
            (None, Vec::new())
        };
        let vis = vis_owned.as_deref().unwrap_or(&api.raw_text);
        api.tool_calls.extend(extra_calls);
        let fr = if !api.tool_calls.is_empty() {
            "tool_calls"
        } else if sess.ended_by_length() {
            "length"
        } else {
            "stop"
        };
        let body = openai::format_completion_json(
            &api.req_id,
            api.created,
            &api.model,
            vis.trim_end(),
            &api.tool_calls,
            fr,
            usage,
            api.return_token_ids.then(|| sess.completion_token_ids()),
        );
        net::finish_api_json(api.conn_idx, &body);
    }
}

fn finish_tool_http(scratch: &mut String, conn_idx: usize, outcome: &tools::ToolOutcome) {
    write_tool_outcome_json_into(
        scratch,
        &outcome.resolved_name,
        &outcome.display_line,
        &outcome.result_text,
    );
    net::finish_http_response(conn_idx, "200 OK", "application/json", scratch.as_bytes());
}

fn apply_tool_completions(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    need_full_repaint: &mut bool,
    hold_static_canvas: &mut bool,
    force_render: &mut bool,
) {
    let events = tools::drain_completions();
    if events.is_empty() {
        return;
    }
    let mut s = shared.borrow_mut();
    for ev in events {
        for eff in ev.effects {
            match eff {
                cranos_runtime::tool_completion::ToolUiEffect::PowerChanged => {
                    set_str_in_place(&mut s.power_label, power::profile().label());
                    s.thermal_pill = power::format_header_pill();
                    s.notify();
                }
                cranos_runtime::tool_completion::ToolUiEffect::LoopCdChanged { label } => {
                    s.loopcd_label = label;
                    s.notify();
                }
                cranos_runtime::tool_completion::ToolUiEffect::AccentRgbChanged([r, g, b]) => {
                    cranos_shell::theme::set_accent((r, g, b));
                    s.notify();
                    *force_render = true;
                }
                cranos_runtime::tool_completion::ToolUiEffect::MaxTokensChanged(mt) => {
                    s.max_gen_tokens = mt;
                }
                cranos_runtime::tool_completion::ToolUiEffect::OpenDemo { tab, gpu } => {
                    #[cfg(feature = "desktop-demo")]
                    s.actions.push(UiAction::OpenDemo { tab, gpu });
                    #[cfg(not(feature = "desktop-demo"))]
                    let _ = (tab, gpu);
                }
                cranos_runtime::tool_completion::ToolUiEffect::OpenComposeApp => {
                    s.actions
                        .push(UiAction::WinOpen(desktop::AppId::ComposeApp));
                    s.notify();
                    *force_render = true;
                }
                cranos_runtime::tool_completion::ToolUiEffect::CanvasDirty { interactive } => {
                    *need_full_repaint = true;
                    *hold_static_canvas = !interactive;
                    s.notify();
                    *force_render = true;
                }
            }
        }
    }
}

fn start_prompt(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    session: &mut Option<LlmSession>,
    prompt: String,
    force_tools: bool,
    greedy: bool,
    max_tokens: usize,
) {
    let trimmed = prompt.trim();
    if trimmed.is_empty() {
        return;
    }
    let prompt_trimmed = if trimmed.len() == prompt.len() {
        prompt
    } else {
        String::from(trimmed)
    };

    let (thinking, tools_enabled) = {
        let mut s = shared.borrow_mut();
        if force_tools && s.sys.has_tools {
            s.tools_enabled = true;
        }
        if session.is_none() {
            if s.loading_progress.is_some() {
                match s.queued_prompt.enqueue(&prompt_trimmed) {
                    Ok(()) => {
                        net::set_queued_prompt_pending(true);
                        kprintln!(
                            "[llm] Queued prompt during model load ({} bytes)",
                            prompt_trimmed.len()
                        );
                        s.draft.clear();
                        s.messages.push(ChatMessage {
                            is_user: true,
                            text: prompt_trimmed,
                            meta: String::new(),
                        });
                        s.messages.push(ChatMessage {
                            is_user: false,
                            text: String::from(
                                "Prompt queued while model is loading (press Esc to cancel load).",
                            ),
                            meta: String::from("queued"),
                        });
                        s.request_scroll_to_bottom(true);
                        s.notify();
                    }
                    Err(reason) => {
                        // Preserve the user's unsent draft when one prompt is already queued.
                        kprintln!("[llm] Rejected extra queued prompt: {}", reason);
                    }
                }
                return;
            }
            s.draft.clear();
            s.messages.push(ChatMessage {
                is_user: true,
                text: prompt_trimmed,
                meta: String::new(),
            });
            s.messages.push(ChatMessage {
                is_user: false,
                text: String::from(
                    "No model is currently loaded. Click Models (F7) to pick a GGUF file from SSD.",
                ),
                meta: String::from("offline"),
            });
            s.request_scroll_to_bottom(true);
            s.notify();
            return;
        }
        s.draft.clear();
        kprintln!("[chat] User: {}", prompt_trimmed);
        s.messages.push(ChatMessage {
            is_user: true,
            text: prompt_trimmed,
            meta: String::new(),
        });
        s.messages.push(ChatMessage {
            is_user: false,
            text: String::new(),
            meta: String::from("starting..."),
        });
        s.request_scroll_to_bottom(true);
        s.notify();
        (s.thinking, s.tools_enabled)
    };

    if let Some(sess) = session.as_mut() {
        // Pre-spin Clevo CPU fan & wake P-state before starting Turn 1 prefill.
        power::pre_spin_for_workload();
        {
            let mut turn_refs = [(false, ""); 16];
            let s = shared.borrow();
            let end = s.messages.len().saturating_sub(1);
            let start = end.saturating_sub(16);
            let slice = &s.messages[start..end];
            for (dst, msg) in turn_refs[..slice.len()].iter_mut().zip(slice.iter()) {
                *dst = (msg.is_user, msg.text.as_str());
            }
            sess.start_chat(
                &turn_refs[..slice.len()],
                thinking,
                tools_enabled,
                greedy,
                max_tokens,
            );
        }
        let mut s = shared.borrow_mut();
        s.phase = sess.phase();
        s.thermal_pill = power::format_header_pill();
        s.notify();
    }
}

enum ExternalHost {
    Cpu(CranposeHost),
    #[cfg(feature = "wgpu-custom")]
    Gpu(wgpu_host::CranposeWgpuHost),
}

impl InteractiveHost for ExternalHost {
    fn set_modifiers(&mut self, modifiers: Modifiers) {
        match self {
            Self::Cpu(h) => h.set_modifiers(modifiers),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(h) => h.set_modifiers(modifiers),
        }
    }
    fn modifiers(&self) -> Modifiers {
        match self {
            Self::Cpu(h) => h.modifiers(),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(h) => h.modifiers(),
        }
    }
    fn pointer_move(&mut self, x: f32, y: f32) -> bool {
        match self {
            Self::Cpu(h) => h.pointer_move(x, y),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(h) => h.pointer_move(x, y),
        }
    }
    fn pointer_button(&mut self, button: PointerButton, pressed: bool) -> bool {
        match self {
            Self::Cpu(h) => h.pointer_button(button, pressed),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(h) => h.pointer_button(button, pressed),
        }
    }
    fn pointer_wheel(&mut self, dx: f32, dy: f32, uptime_ms: u64) -> bool {
        match self {
            Self::Cpu(h) => h.pointer_wheel(dx, dy, uptime_ms),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(h) => h.pointer_wheel(dx, dy, uptime_ms),
        }
    }
    fn key_event(&mut self, key: KeyCode, shortcut: KeyCode, event_type: KeyEventType) -> bool {
        match self {
            Self::Cpu(h) => h.key_event(key, shortcut, event_type),
            #[cfg(feature = "wgpu-custom")]
            Self::Gpu(h) => h.key_event(key, shortcut, event_type),
        }
    }
}

fn run_external_app(
    app: ExternalApp,
    hw_fb: &mut fb::Framebuffer,
    ui_scale: f32,
    mut cursor_x: f32,
    mut cursor_y: f32,
    mut cursor_moved: bool,
) -> ! {
    #[cfg(feature = "wgpu-custom")]
    if let Some(pack) = app.shader_pack {
        match wgpu_custom::load_shader_pack(pack) {
            Ok(n) => kprintln!("[app] loaded {} embedded sm_75 shaders for {}", n, app.name),
            Err(err) => kprintln!("[app] embedded shader pack error for {}: {}", app.name, err),
        }
    }
    #[cfg(not(feature = "wgpu-custom"))]
    let _ = app.shader_pack;

    #[cfg(feature = "wgpu-custom")]
    if app.prefer_gpu
        && !power::snapshot().is_hypervisor
        && nvgpu::has_supported_gpu()
        && !nvgpu::is_ready()
    {
        match nvgpu::init_gsp() {
            Ok(_) => wgpu_custom::reset_gr_fault(),
            Err(err) => kprintln!("[app] GPU unavailable, using CPU: {}", err),
        }
    }
    let content = app.content;
    let mut host = {
        #[cfg(feature = "wgpu-custom")]
        let gpu_host = if app.prefer_gpu && nvgpu_exec::is_compute_ready() {
            match wgpu_host::CranposeWgpuHost::new(
                hw_fb.width,
                hw_fb.height,
                ui_scale,
                SystemTheme::Dark,
                app.fonts,
                content,
            ) {
                Ok(mut h) => {
                    h.mark_dirty();
                    let _ = h.render_frame();
                    let _ = h.flip(true);
                    Some(ExternalHost::Gpu(h))
                }
                Err(err) => {
                    kprintln!(
                        "[app] GPU host unavailable for {} ({}); using CPU",
                        app.name,
                        err
                    );
                    None
                }
            }
        } else {
            None
        };
        #[cfg(not(feature = "wgpu-custom"))]
        let gpu_host: Option<ExternalHost> = {
            let _ = app.prefer_gpu;
            None
        };
        gpu_host.unwrap_or_else(|| {
            let mut h = CranposeHost::new(
                hw_fb.width,
                hw_fb.height,
                ui_scale,
                SystemTheme::Dark,
                app.fonts,
                content,
            );
            let _ = h.tick_and_present(cpu::now_nanos(), hw_fb, true, cursor_moved);
            ExternalHost::Cpu(h)
        })
    };
    kprintln!(
        "[CRANOS_READY] boot={}ms app={}",
        cpu::now_nanos() / 1_000_000,
        app.name
    );
    loop {
        i2c_hid::poll();
        input::poll_serial();
        let polled_ns = cpu::now_nanos();
        let mut pointer_dirty = false;
        while let Some(keyed) = input::pop_key(polled_ns) {
            let _ = route_host_input(
                &mut host,
                &keyed,
                hw_fb.width,
                hw_fb.height,
                ui_scale,
                &mut cursor_x,
                &mut cursor_y,
                &mut cursor_moved,
                &mut pointer_dirty,
            );
        }
        fb::sync_live_cursor(cursor_x as u32, cursor_y as u32);
        if pointer_dirty {
            let _ = host.pointer_move(cursor_x / ui_scale, cursor_y / ui_scale);
        }
        match &mut host {
            ExternalHost::Cpu(h) => {
                let _ = h.tick_and_present(cpu::now_nanos(), hw_fb, false, cursor_moved);
            }
            #[cfg(feature = "wgpu-custom")]
            ExternalHost::Gpu(h) => {
                let _ = h.tick();
            }
        }
        if cursor_moved {
            match &host {
                ExternalHost::Cpu(_) => hw_fb.draw_cursor(cursor_x as u32, cursor_y as u32),
                #[cfg(feature = "wgpu-custom")]
                ExternalHost::Gpu(_) => {
                    hw_fb.draw_cursor_direct(cursor_x as u32, cursor_y as u32, false)
                }
            }
        }
        power::tick(false);
        if !input::has_pending() {
            core::hint::spin_loop();
        }
    }
}

fn kernel_main(
    boot_info_ptr: u64,
    external_app: Option<ExternalApp>,
    mut trace: boot_trace::Trace,
    has_update: bool,
    roots: Option<[u8; 8]>,
) -> ! {
    gdt::init();
    core_tls::init_bsp();
    idt::init();

    serial::init();
    kprintln!("\n======================================================");
    kprintln!("  {RELEASE} — Bare-Metal Desktop, RTX 2070 LLM+UI & Kiwix");
    kprintln!("======================================================");

    let boot_info = unsafe { &*(boot_info_ptr as *const BootInfo) };
    if boot_info.magic != BOOT_INFO_MAGIC {
        kprintln!("FATAL: invalid BootInfo magic: {:#x}", boot_info.magic);
        loop {
            unsafe { asm!("cli; hlt") };
        }
    }

    warm_handoff::snapshot_boot_info(boot_info_ptr, has_update);

    if has_update {
        // SAFETY: the loader gives this page to the kernel, and nobody reads it yet.
        store_key::take(unsafe {
            &mut (*(boot_info_ptr as *mut cranos_boot_info::slots::BootInfoV2)).board_key
        });
    }

    // Old loaders only provide the BootInfo prefix. The V2 entry tag
    // explicitly grants access to the initialized tail in the same page.
    let extended = has_update
        .then(|| unsafe { &*(boot_info_ptr as *const cranos_boot_info::slots::BootInfoV2) });
    trace.set_loader_timing(extended.and_then(|b| b.loader_timing.get()));
    trace.firmware_exit = extended.and_then(|b| b.firmware_exit.get());
    let update = extended.map(|b| b.update);
    boot_slots::init(boot_info.active_slot, boot_info.watchdog_secs, extended);
    pal::seed_random(
        extended
            .and_then(|b| b.firmware_random.bytes())
            .map_or(&[], |bytes| &bytes[..]),
    );
    let trial_watchdog_secs =
        cranos_boot_info::watchdog::decode_trial_watchdog_word(boot_info.trial_watchdog_tagged);
    let initial_watchdog_secs = cranos_boot_info::watchdog::WatchdogPolicy::new(
        boot_info.watchdog_secs,
        trial_watchdog_secs,
        update.is_some_and(|u| u.trial_boot != 0),
    )
    .effective_secs();
    kprintln!(
        "[boot] Active slot={} watchdog={}s",
        boot_slots::active_slot_label(),
        initial_watchdog_secs
    );
    fb::register_diag_fb(&boot_info.fb);
    fb::diag_strip(1, 0x0038_BDF8, 6);

    cpu::enable_simd_on_current_core();
    idt::init_simd();
    cpu::enable_nxe_on_current_core();
    cpu::configure_pat_wc();
    let feats = cpu::detect_features();
    let (tsc_hz, tsc_source) = cpu::calibrate_tsc();
    trace.mark("cpu");
    let mem_stats = mem::init(boot_info);
    trace.mark("memory");
    fb::diag_strip(2, 0x0038_BDF8, 6);

    *KERNEL_MAIN_AFTER_STD.lock() = Some(KernelMainAfterStd {
        boot_info_ptr,
        external_app,
        trace,
        has_update,
        roots,
        feats,
        tsc_hz,
        tsc_source,
        mem_stats,
        trial_watchdog_secs,
    });
    pal::enter_std_runtime(kernel_main_after_std_trampoline)
}

struct KernelMainAfterStd {
    boot_info_ptr: u64,
    external_app: Option<ExternalApp>,
    trace: boot_trace::Trace,
    has_update: bool,
    roots: Option<[u8; 8]>,
    feats: cpu::CpuFeatures,
    tsc_hz: u64,
    tsc_source: &'static str,
    mem_stats: mem::MemoryStats,
    trial_watchdog_secs: u32,
}

static KERNEL_MAIN_AFTER_STD: sync::SpinMutex<Option<KernelMainAfterStd>> =
    sync::SpinMutex::new(None);

fn kernel_main_after_std_trampoline() -> ! {
    let ctx = KERNEL_MAIN_AFTER_STD
        .lock()
        .take()
        .expect("kernel_main_after_std invoked once");
    kernel_main_after_std(ctx)
}

fn kernel_main_after_std(ctx: KernelMainAfterStd) -> ! {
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
    let mut startup = startup::Startup::new(zero_block_plan.scan_models_at_boot);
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
    let mut defer_zims = !zero_block_plan.scan_zims_at_boot;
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
    let mut hw_fb = fb::Framebuffer::new(boot_info.fb);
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
    let mut demo_ui: Option<demo_host::DemoSession> = None;
    let mut gpu_user_unloaded = false;

    let mut cursor_x = (boot_info.fb.width as f32) * 0.5;
    let mut cursor_y = (boot_info.fb.height as f32) * 0.5;
    let mut cursor_moved = xhci_hids > 0;
    let mut ring_field = desktop::InputTarget::None;
    let mut last_usb_ctrls = xhci_ctrls;
    let mut last_usb_hids = xhci_hids;
    let mut key_tracker = cranos_runtime::focus_contract::KeyRecipientTracker::new();
    let mut delete_held = false;
    let mut was_guest_target: Option<cranos_runtime::focus_contract::HostWindowId> = None;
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
    let (mut idle, mut dark) = (Idle::new(), false);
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
    let mut certify_trial = update.is_some_and(|u| u.trial_boot == 1)
        && model_ok
        && boot_slots::mounted()
        && worker_mask.load(Ordering::Relaxed).count_ones() as usize == smp::physical_cores();
    let mark_ready = |trace: &mut boot_trace::Trace, loaded: bool| {
        kprintln!(
            "[CRANOS_READY] boot={}ms model_loaded={}",
            cpu::now_nanos() / 1_000_000,
            loaded
        );
        trace.mark("ready");
    };
    let mut deferred = if startup.pending() {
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

    let mut last_blink_ns = cpu::now_nanos();
    let mut last_stream_render_ns = cpu::now_nanos();
    let mut clock_scratch = String::with_capacity(32);
    let mut http_resp_scratch = String::with_capacity(2048);
    let mut last_net_check_ns = cpu::now_nanos();
    let mut watchdog_activity_ns = cpu::now_nanos();
    let mut active_model_load = model_loader::ActiveModelLoad::new();
    let mut gsp_autostart = gsp_autostart::GspAutoStart::new(desktop_ready_ns);
    // The panel of a restart on the screen.
    let (mut end_panels, mut ended_panels) = (Vec::new(), Vec::new());
    let mut last_ram_rev = cranscript::ram_files_rev();
    let mut last_wifi_rev = wifi::ui_revision();
    let mut last_windows_launch_rev = win_agent_host::pending_launch_revision();
    let mut last_temp_disk_rev = svm_uefi::temp_disk_revision();
    let mut last_display_inventory_epoch = gpu_bridge::display_inventory_epoch();
    let mut check_windows_notices = true;
    let mut last_net_rev = net::interfaces_revision();
    buttons::init();
    let mut brightness_key = None;
    let mut last_host_diag = if power::snapshot().is_hypervisor {
        ui.debug_summary()
    } else {
        String::new()
    };
    let mut api_req_seq = 0u64;
    let mut active_api: Option<ActiveApiStream> = None;
    let mut terminal_build: Option<tools::BuildReceipt> = None;
    let mut boot_autostart = BootAutostart::new(!diagnostics && external_app.is_none());
    let mut net_tasks = net_tasks::NetTasks::new();

    loop {
        pass_time::mark();
        let mut input_triggered_render = false;
        ps2::poll();
        xhci::poll();
        i2c_hid::poll();
        input::poll_serial();
        let polled_ns = cpu::now_nanos();
        // Start DHCP + BootAutostart (including GPU-service pre-warm) as soon as core
        // NVMe/SATA volumes, audio, and wired Ethernet are up, overlapping them with slow
        // xHCI USB enumeration and Wi-Fi firmware load. Keep external API/VR listeners gated
        // until full deferred discovery finishes so remote clients never see a partial catalog.
        if deferred.as_ref().is_none_or(startup::Startup::core_ready) {
            net::poll();
            if s3_sleep::take_resume_repaint() {
                idle.used(cpu::now_nanos());
                if dark {
                    dark = false;
                    fb::set_dark(false);
                }
                if sync_cover(&mut cover, &mut ui, &hw_fb, ui_scale, &ui_fonts, dark) {
                    key_tracker.forget_host_keys();
                    delete_held = false;
                }
                if let Some(cover) = &mut cover {
                    cover.poll(dark);
                    repaint_full_cranpose(cover.host(), &mut hw_fb, cursor_moved);
                } else {
                    repaint_full_cranpose(&mut ui, &mut hw_fb, cursor_moved);
                }
            } else if sync_cover(&mut cover, &mut ui, &hw_fb, ui_scale, &ui_fonts, dark) {
                key_tracker.forget_host_keys();
                delete_held = false;
                if let Some(cover) = &mut cover {
                    cover.poll(dark);
                    repaint_full_cranpose(cover.host(), &mut hw_fb, cursor_moved);
                }
            }
            input_triggered_render |= boot_autostart.poll(&shared, &mut ui);
            if boot_autostart.is_done() {
                prepare::poll(idle.rests_ns(polled_ns));
            }
        }
        if deferred.is_none() {
            vr_host::poll();
            crandesk_app::poll();
            svm_uefi::poll();
            gpu_bridge::present_drm_displays_if_active(cpu::now_nanos());
            let disp_epoch = gpu_bridge::display_inventory_epoch();
            if disp_epoch != last_display_inventory_epoch {
                last_display_inventory_epoch = disp_epoch;
                let outputs = gpu_bridge::display_outputs_snapshot().map(Rc::new);
                let mut s = shared.borrow_mut();
                s.display_outputs = outputs;
                s.notify();
            }
            if let Some(res) = gpu_bridge::take_display_mode_result() {
                let mut s = shared.borrow_mut();
                match res {
                    Ok(inv) => {
                        if let Some(inv) = inv {
                            s.display_outputs = Some(Rc::new(inv));
                        }
                        s.desktop
                            .show_toast(String::from("Display mode applied"), cpu::now_nanos());
                    }
                    Err(err) => {
                        s.desktop.show_toast(err, cpu::now_nanos());
                    }
                }
                s.notify();
            }
            if let Some(msg) = app_installer::poll_install_completion() {
                program_icons::look_again();
                let mut s = shared.borrow_mut();
                s.desktop.show_toast(
                    cranos_runtime::user_message::install_notice(&msg),
                    cpu::now_nanos(),
                );
                s.notify();
            } else if app_installer::poll_progress_ui_tick(cpu::now_nanos()) {
                shared.borrow_mut().notify();
            }
            net_tasks.poll(&shared);
        }

        if defer_zims
            && deferred.is_none()
            && shared.borrow().desktop.is_visible(desktop::AppId::Kiwix)
        {
            defer_zims = false;
            tools_look::kiwix_discover(&shared, false);
        }
        if deferred.is_none()
            && !shared.borrow().models_scanned
            && shared.borrow().desktop.is_visible(desktop::AppId::Models)
            && !active_model_load.is_scanning_models()
        {
            active_model_load.start_rescan();
        }

        // Reap completions before every client gets its turn. In particular,
        // a later client must not consume the wakeup for an earlier one just
        // before idle. ready_before_idle checks any new transfers below.
        cpu::poll_rate();
        nvme::background::poll();
        fat32::poll();
        while let Some((path, why)) = fat32::take_failure() {
            let mut s = shared.borrow_mut();
            s.desktop.show_toast(
                cranos_runtime::user_message::file_not_saved(&path, why),
                cpu::now_nanos(),
            );
            s.notify();
        }
        guest_volume::poll_closing();
        storage_bridge::poll_restart();
        let storage_ui_changed = storage_bridge::take_ui_changed();
        if let Some(done) = storage_bridge::poll_user_eject() {
            let mut s = shared.borrow_mut();
            if done.notify_ui {
                s.desktop
                    .show_toast(storage_bridge::eject_toast(done.result), cpu::now_nanos());
            }
            s.notify();
        } else if storage_ui_changed && shared.borrow().desktop.is_visible(desktop::AppId::Triage) {
            shared.borrow_mut().notify();
        }
        toolchain::poll();

        if deferred.is_none() && sticks::poll() {
            files_ui::sticks_changed(&UiHandle(Rc::clone(&shared)));
        }

        // Poll once per pass. Guest state lives in the job, independently of
        // the HTTP connection, model, chat history or foreground window.
        // Wait for deferred device discovery (SATA, USB xHCI, volumes, audio,
        // network) before running restored driver boot probes or services.
        let drivers_busy = if deferred.is_none() {
            driver_host::poll() | dev_loop::poll()
        } else {
            false
        };
        let (triage_busy, triage_for_llm) = triage_look::poll(&shared);
        let guest_busy = tools::poll_guest()
            | worker::poll_worker()
            | drivers_busy
            | files_ui::poll(&shared)
            | disk_look::poll(&shared)
            | triage_busy
            | memory_check::poll()
            | tools_look::poll(&shared)
            | app_installer::poll(&shared)
            | vr_captures::poll()
            | boot_slots::poll()
            | sticks::is_busy();
        if let Some(report) = triage_for_llm {
            start_triage_llm_diagnosis(&shared, &mut session, &report);
        }
        if deferred.is_none() && !input_triggered_render {
            // Prefetch persisted app snapshots into RAM in the background without locking the
            // physical RTX GPU into Venus mode (leaving it free for automatic LLM GPU compute
            // or on-demand Venus launch).
            let _ = vm_snapshot_store::step_prefetch();
            if !boot_trace::snapshot_store_recorded() && vm_snapshot_store::is_open() {
                boot_trace::record_snapshot_store_ready();
            }
            if program_icons::step() {
                shared.borrow_mut().notify();
            }
        }
        if deferred.is_none() {
            // Without the volumes the store seems to have no file until the power-off.
            compiled_shaders::step();
        }
        // The copies of closed programs go to the disk in short steps.
        let saving = vm_snapshot_host::step();
        if vm_snapshot_store::create::take_ui_changed()
            && shared.borrow().desktop.is_visible(desktop::AppId::Triage)
        {
            shared.borrow_mut().notify();
        }
        if terminal_build
            .as_ref()
            .is_some_and(tools::is_build_complete)
            && let Some((inv, outcome)) =
                terminal_build.take().and_then(tools::take_completed_build)
        {
            let _ = tools::commit_outcome(inv, &outcome);
            let mut s = shared.borrow_mut();
            let (kind, message) = tools::terminal_result(outcome);
            s.terminal.push(kind, message);
            s.scroll_app_to_end(desktop::AppId::Terminal);
            s.notify();
        }
        while let Some((conn_idx, inv, outcome)) = net::take_completed_build() {
            let _ = tools::commit_outcome(inv, &outcome);
            finish_tool_http(&mut http_resp_scratch, conn_idx, &outcome);
        }

        // Dispatch deferred bare-metal HTTP rescue/tool/script/PCAP/model actions safely outside NET_STATE borrow
        while let Some(http_act) = net::take_pending_http_action() {
            watchdog_activity_ns = cpu::now_nanos();
            match http_act {
                net::PendingHttpAction::Triage { conn_idx } => {
                    triage_look::start_http_triage(conn_idx);
                }
                net::PendingHttpAction::Bundle { conn_idx } => {
                    triage_look::start_http_bundle(conn_idx);
                }
                net::PendingHttpAction::BootSlots { conn_idx, op } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        boot_slots::start_http(client, op);
                    }
                }
                net::PendingHttpAction::WarmReboot { conn_idx, req } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        warm_handoff::start_http(client, req);
                    }
                }
                net::PendingHttpAction::DevKernelOp {
                    conn_idx,
                    caller,
                    body,
                } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        dev_loop::start_kernel_op_http(client, caller, body);
                    }
                }
                net::PendingHttpAction::Pcap {
                    conn_idx,
                    duration_ms,
                } => match net::capture_pcap(duration_ms) {
                    Ok((pcap, count)) => {
                        let extra = format_pcap_headers(count);
                        net::finish_http_response_extra(
                            conn_idx,
                            "200 OK",
                            "application/vnd.tcpdump.pcap",
                            &extra,
                            &pcap,
                        );
                    }
                    Err(e) => {
                        let body = format_bare_json_error(e);
                        net::finish_http_response(
                            conn_idx,
                            "500 Internal Server Error",
                            "application/json",
                            body.as_bytes(),
                        );
                    }
                },
                net::PendingHttpAction::Tool {
                    conn_idx,
                    name,
                    payload,
                    as_llm,
                } => {
                    let caller = if as_llm {
                        cranos_runtime::dev_loop::DevCaller::Llm
                    } else {
                        cranos_runtime::dev_loop::DevCaller::User
                    };
                    let loopcd_label = shared.borrow().loopcd_label;
                    let (
                        model_name,
                        model_size_mib,
                        kv_pos,
                        is_looped,
                        prefill_cores,
                        decode_cores,
                    ) = match session.as_ref() {
                        Some(s) => (
                            s.model_name(),
                            s.model_size_mib(),
                            s.metrics.kv_pos,
                            s.is_looped(),
                            s.worker_count(),
                            s.decode_worker_count(),
                        ),
                        None => (
                            "none",
                            0,
                            0,
                            false,
                            smp::physical_cores(),
                            smp::physical_cores(),
                        ),
                    };
                    let ctx = tools::ToolContext {
                        model_name,
                        model_size_mib,
                        kv_pos,
                        max_seq_len,
                        is_looped,
                        loopcd_label,
                        prefill_cores,
                        decode_cores,
                        caller,
                    };
                    let Ok(invocation) = tools::try_begin_invocation() else {
                        let body = b"{\"ok\":false,\"error\":\"pending tool completion queue full; retry shortly\"}\n";
                        net::finish_http_response(
                            conn_idx,
                            "503 Service Unavailable",
                            "application/json",
                            body,
                        );
                        continue;
                    };
                    let is_boot_slots = if !name.trim().is_empty() {
                        name.trim() == "boot_slots"
                    } else {
                        extract_json_str_cow(&payload, "name").as_deref() == Some("boot_slots")
                    };
                    if is_boot_slots {
                        if let Some(client) = net::HttpClient::new(conn_idx) {
                            boot_slots::start_tool_http(
                                client,
                                invocation,
                                String::from("boot_slots"),
                                payload,
                                caller,
                            );
                        } else {
                            let _ = tools::commit_outcome(
                                invocation,
                                &tools::ToolOutcome::plain(
                                    String::from("boot_slots"),
                                    String::from("[tool boot_slots -> client disconnected]"),
                                    String::from("error: client disconnected"),
                                ),
                            );
                        }
                        continue;
                    }
                    let mut outcome = tools::execute_tool(&name, &payload, &ctx);
                    if let Some(mut ticket) = outcome.wait_for_build.take() {
                        ticket.attach_invocation(invocation);
                        net::await_build(conn_idx, ticket);
                        continue;
                    }
                    let _ = tools::commit_outcome(invocation, &outcome);
                    finish_tool_http(&mut http_resp_scratch, conn_idx, &outcome);
                }
                net::PendingHttpAction::Script {
                    conn_idx,
                    code,
                    arg,
                } => match cranscript::run_script(&code, arg.as_deref()) {
                    Ok(r) => {
                        write_cranscript_ok_json_into(
                            &mut http_resp_scratch,
                            &r.return_val,
                            &r.output,
                            r.steps as u64,
                            r.elapsed_us,
                            r.drew_canvas,
                        );
                        net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            http_resp_scratch.as_bytes(),
                        );
                    }
                    Err(e) => {
                        send_json_err(
                            &mut http_resp_scratch,
                            conn_idx,
                            "400 Bad Request",
                            &e.message,
                        );
                    }
                },
                net::PendingHttpAction::Sandbox {
                    conn_idx,
                    code,
                    a0,
                    a1,
                    a2,
                    a3,
                    timeout_ms,
                } => {
                    let res = sandbox::exec_x86_ring3(&code, a0, a1, a2, a3, timeout_ms);
                    let status = match &res {
                        Ok(_) => "200 OK",
                        Err(sandbox::SandboxError::Fault(_)) => "200 OK",
                        Err(sandbox::SandboxError::Assemble(_)) => "400 Bad Request",
                        Err(sandbox::SandboxError::NotReady(_)) => "503 Service Unavailable",
                    };
                    let body = sandbox::format_result_json(&res);
                    net::finish_http_response(
                        conn_idx,
                        status,
                        "application/json",
                        body.as_bytes(),
                    );
                }
                net::PendingHttpAction::LoadModel {
                    conn_idx,
                    selector,
                    backend,
                    fallback,
                    open_chat,
                } => {
                    let mut profile = cranos_runtime::boot_profile::BootProfile::headless();
                    profile.open_chat = open_chat;
                    if let Some(b) = backend.as_deref() {
                        match cranos_runtime::boot_profile::PreferredBackend::parse(b) {
                            Ok(parsed) => profile.backend = parsed,
                            Err(err) => {
                                send_json_err(
                                    &mut http_resp_scratch,
                                    conn_idx,
                                    "400 Bad Request",
                                    err,
                                );
                                continue;
                            }
                        }
                    }
                    if let Some(f) = fallback.as_deref() {
                        match cranos_runtime::boot_profile::FallbackPolicy::parse(f) {
                            Ok(parsed) => profile.fallback = parsed,
                            Err(err) => {
                                send_json_err(
                                    &mut http_resp_scratch,
                                    conn_idx,
                                    "400 Bad Request",
                                    err,
                                );
                                continue;
                            }
                        }
                    }
                    if let Some(sess) = session.as_mut()
                        && sess.is_busy()
                    {
                        sess.stop();
                        if let Some(api) = active_api.take() {
                            finish_active_api(api, sess);
                        }
                    }
                    let load_ctx = nvgpu_qwen4::effective_max_seq_len(max_seq_len);
                    active_model_load.start_http(
                        conn_idx,
                        selector,
                        load_ctx,
                        profile,
                        &shared,
                        &mut session,
                    );
                }
                net::PendingHttpAction::DemoMode {
                    conn_idx,
                    open,
                    tab,
                    gpu,
                } => {
                    #[cfg(feature = "desktop-demo")]
                    {
                        if open {
                            match open_demo_session(
                                boot_info.fb.width,
                                boot_info.fb.height,
                                ui_scale,
                                tab.as_deref(),
                                gpu,
                                &mut hw_fb,
                                cursor_x,
                                cursor_y,
                                cursor_moved,
                            ) {
                                Ok(session) => {
                                    let is_gpu = session.is_gpu();
                                    demo_ui = Some(session);
                                    let t_label = tab.as_deref().unwrap_or("default");
                                    write_demo_mode_ok_json_into(
                                        &mut http_resp_scratch,
                                        is_gpu,
                                        t_label,
                                    );
                                    net::finish_http_response(
                                        conn_idx,
                                        "200 OK",
                                        "application/json",
                                        http_resp_scratch.as_bytes(),
                                    );
                                }
                                Err(err) => {
                                    write_demo_mode_err_json_into(&mut http_resp_scratch, &err);
                                    net::finish_http_response(
                                        conn_idx,
                                        "500 Internal Server Error",
                                        "application/json",
                                        http_resp_scratch.as_bytes(),
                                    );
                                }
                            }
                        } else {
                            close_demo_session(&mut demo_ui, &mut ui, &mut hw_fb, cursor_moved);
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                b"{\"ok\":true,\"active\":false}\n",
                            );
                        }
                    }
                    #[cfg(not(feature = "desktop-demo"))]
                    {
                        let _ = (open, tab, gpu);
                        net::finish_http_response(
                            conn_idx,
                            "501 Not Implemented",
                            "application/json",
                            b"{\"ok\":false,\"error\":\"rebuild cranos-kernel with --features desktop-demo\"}\n",
                        );
                    }
                }
                net::PendingHttpAction::RemoteWindow { conn_idx, cmd } => {
                    match remote_window::execute(cmd) {
                        Ok(body) => net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            body.as_bytes(),
                        ),
                        Err(err) => {
                            send_json_err(
                                &mut http_resp_scratch,
                                conn_idx,
                                "502 Bad Gateway",
                                &err,
                            );
                        }
                    }
                }
                net::PendingHttpAction::UnloadModel { conn_idx } => {
                    unload_active_model_async(
                        "Remote HTTP",
                        &mut gsp_autostart,
                        &mut active_model_load,
                        &mut session,
                        &mut active_api,
                        &shared,
                    );
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        b"{\"ok\":true,\"unloaded\":true}\n",
                    );
                }
                net::PendingHttpAction::WebSearch {
                    conn_idx,
                    query,
                    limit,
                    engine,
                } => {
                    net_tasks.spawn_http_web_search(conn_idx, query, limit, engine);
                }
                net::PendingHttpAction::WebFetch {
                    conn_idx,
                    url,
                    max_chars,
                } => {
                    net_tasks.spawn_http_web_fetch(conn_idx, url, max_chars);
                }
                net::PendingHttpAction::SearchIndex {
                    conn_idx,
                    path,
                    max_files,
                    max_mb,
                } => {
                    tools_look::http_search_index(conn_idx, path, max_files, max_mb);
                }
                net::PendingHttpAction::SaveCaptures { conn_idx } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        vr_captures::retry_unsaved(client);
                    }
                }
                net::PendingHttpAction::StopStorageService { conn_idx } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        storage_bridge::start_http_eject(client);
                    }
                    shared.borrow_mut().notify();
                }
                net::PendingHttpAction::WriteText {
                    conn_idx,
                    path,
                    text,
                } => {
                    net_tasks.spawn_http(conn_idx, storage_bridge::write_text(path, text));
                }
                net::PendingHttpAction::Files {
                    conn_idx,
                    action,
                    path,
                    dst,
                } => {
                    net_tasks.spawn_http(conn_idx, storage_bridge::host_vfs_op(action, path, dst));
                }
                net::PendingHttpAction::ZimList { conn_idx, rescan } => {
                    tools_look::http_zim_list(conn_idx, rescan);
                }
                net::PendingHttpAction::ListModels { conn_idx, rescan } => {
                    active_model_load.start_http_list(conn_idx, rescan, &shared);
                }
                net::PendingHttpAction::ZimSearch {
                    conn_idx,
                    query,
                    archive,
                    mode,
                    limit,
                } => {
                    tools_look::http_zim_search(conn_idx, query, archive, mode, limit);
                }
                net::PendingHttpAction::ZimRead {
                    conn_idx,
                    archive,
                    path,
                    max_chars,
                    offset,
                    raw,
                } => {
                    tools_look::http_zim_read(conn_idx, archive, path, max_chars, offset, raw);
                }
                net::PendingHttpAction::Desktop { conn_idx, payload } => {
                    if !payload.trim().is_empty() {
                        let act_cow = extract_json_str_cow(&payload, "action");
                        let act = act_cow.as_deref().unwrap_or("");
                        let app_opt = extract_json_str_cow(&payload, "app")
                            .and_then(|a| desktop::AppId::parse(&a));
                        let surface = tools::extract_json_u64(&payload, "surface_id").unwrap_or(0);
                        if app_opt == Some(desktop::AppId::Guest)
                            // Only a focus request may name a guest behind the current one.
                            && !(act.eq_ignore_ascii_case("focus") && live_window::focus_session(surface))
                            && surface != live_window::surface()
                            && surface != live_window::common_surface()
                        {
                            net::finish_http_response(
                                conn_idx,
                                "409 Conflict",
                                "application/json",
                                br#"{"error":"missing or expired surface_id"}"#,
                            );
                            continue;
                        }
                        if act.eq_ignore_ascii_case("open") || act.eq_ignore_ascii_case("focus") {
                            if let Some(id) = app_opt {
                                refresh_app_open_state(&shared, id);
                                if id == desktop::AppId::Guest && surface == 0 {
                                    open_containers(&mut ui, &shared);
                                } else {
                                    open_builtin_window(&mut ui, &shared, id);
                                }
                                let mut s = shared.borrow_mut();
                                if let (Some(x), Some(y), Some(w), Some(h)) = (
                                    tools::extract_json_u64(&payload, "x"),
                                    tools::extract_json_u64(&payload, "y"),
                                    tools::extract_json_u64(&payload, "w"),
                                    tools::extract_json_u64(&payload, "h"),
                                ) {
                                    s.desktop
                                        .set_rect(id, x as f32, y as f32, w as f32, h as f32);
                                }
                                s.notify();
                            }
                        } else if act.eq_ignore_ascii_case("close")
                            || act.eq_ignore_ascii_case("quit")
                        {
                            if let Some(id) = app_opt {
                                let close = if act.eq_ignore_ascii_case("quit") {
                                    live_window::quit
                                } else {
                                    live_window::close
                                };
                                let mut s = shared.borrow_mut();
                                if id == desktop::AppId::Guest && surface != 0 {
                                    #[cfg(feature = "wgpu-custom")]
                                    crate::wgpu_custom::revoke_surface_shaders(surface);
                                    live_window::close_and_show_next(surface, close);
                                } else {
                                    s.desktop.close(id);
                                }
                                s.notify();
                            }
                        } else if act.eq_ignore_ascii_case("minimize") {
                            if let Some(id) = app_opt {
                                let mut s = shared.borrow_mut();
                                s.desktop.minimize(id);
                                s.notify();
                            }
                        } else if act.eq_ignore_ascii_case("maximize") {
                            if let Some(id) = app_opt {
                                let mut s = shared.borrow_mut();
                                s.desktop.toggle_maximize(id);
                                s.notify();
                            }
                        } else if act.eq_ignore_ascii_case("minimize_all") {
                            let mut s = shared.borrow_mut();
                            live_window::minimize_v2_windows(None);
                            s.desktop.minimize_all();
                            s.notify();
                        } else if act.eq_ignore_ascii_case("tile") {
                            let mut s = shared.borrow_mut();
                            s.desktop.set_layout(desktop::LayoutMode::Tiled);
                            s.notify();
                        } else if act.eq_ignore_ascii_case("float") {
                            let mut s = shared.borrow_mut();
                            s.desktop.set_layout(desktop::LayoutMode::Floating);
                            s.notify();
                        } else if act.eq_ignore_ascii_case("snap") {
                            if let Some(id) = app_opt
                                && let Some(zone) = extract_json_str_cow(&payload, "zone")
                                    .and_then(|z| desktop::SnapZone::parse(&z))
                            {
                                let mut s = shared.borrow_mut();
                                s.desktop.snap_window(id, zone);
                                s.desktop.show_toast(
                                    join3(id.name(), ": ", zone.label()),
                                    cpu::now_nanos(),
                                );
                                s.notify();
                            }
                        } else if act.eq_ignore_ascii_case("workspace") {
                            if let Some(id) = tools::extract_json_u64(&payload, "id") {
                                let ws = id.saturating_sub(1).min(1) as u8;
                                let mut s = shared.borrow_mut();
                                s.desktop.switch_workspace(ws);
                                s.notify();
                            }
                        } else if act.eq_ignore_ascii_case("move_ws") {
                            if let (Some(id), Some(ws_num)) =
                                (app_opt, tools::extract_json_u64(&payload, "id"))
                            {
                                let ws = ws_num.saturating_sub(1).min(1) as u8;
                                let mut s = shared.borrow_mut();
                                s.desktop.move_to_workspace(id, ws);
                                s.notify();
                            }
                        } else if act.eq_ignore_ascii_case("context_menu") {
                            let x = tools::extract_json_u64(&payload, "x").unwrap_or(180) as f32;
                            let y = tools::extract_json_u64(&payload, "y").unwrap_or(140) as f32;
                            let mut s = shared.borrow_mut();
                            s.desktop.open_context_menu(x, y);
                            s.notify();
                        } else if act.eq_ignore_ascii_case("launcher") {
                            let mut s = shared.borrow_mut();
                            s.desktop.toggle_launcher();
                            s.notify();
                        } else if act.eq_ignore_ascii_case("power_menu") {
                            let mut s = shared.borrow_mut();
                            let next = !s.desktop.power_menu_open;
                            s.desktop.close_popovers();
                            s.desktop.power_menu_open = next;
                            s.notify();
                        } else if act.eq_ignore_ascii_case("kiwix_search") {
                            let q = tools::extract_json_str(&payload, "query").unwrap_or_default();
                            let arch = tools::extract_json_str(&payload, "archive");
                            {
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Kiwix);
                                if let Some(a) = arch {
                                    s.kiwix.selected_archive = a;
                                }
                                s.kiwix.query = q;
                                s.actions.push(UiAction::KiwixSearch);
                                s.notify();
                            }
                        } else if act.eq_ignore_ascii_case("kiwix_open") {
                            let arch =
                                tools::extract_json_str(&payload, "archive").unwrap_or_default();
                            let path =
                                tools::extract_json_str(&payload, "path").unwrap_or_default();
                            {
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Kiwix);
                                s.actions.push(UiAction::KiwixOpen {
                                    archive: arch,
                                    path,
                                    offset: 0,
                                });
                                s.notify();
                            }
                        } else if act.eq_ignore_ascii_case("terminal") {
                            let cmd = tools::extract_json_str(&payload, "cmd").unwrap_or_default();
                            let mut s = shared.borrow_mut();
                            s.desktop.open_or_focus(desktop::AppId::Terminal);
                            s.actions.push(UiAction::TerminalExec(cmd));
                            s.notify();
                        } else if act.eq_ignore_ascii_case("files_cd") {
                            let path = tools::extract_json_str(&payload, "path")
                                .unwrap_or_else(|| String::from("vol0:/"));
                            let mut s = shared.borrow_mut();
                            s.desktop.open_or_focus(desktop::AppId::Files);
                            s.actions.push(UiAction::FilesNavigate(path));
                            s.notify();
                        } else if act.eq_ignore_ascii_case("files_change") {
                            match file_ops::api(&payload) {
                                Ok(body) => {
                                    http_resp_scratch.clear();
                                    http_resp_scratch.reserve(body.len() + 1);
                                    http_resp_scratch.push_str(&body);
                                    http_resp_scratch.push('\n');
                                    net::finish_http_response(
                                        conn_idx,
                                        "200 OK",
                                        "application/json",
                                        http_resp_scratch.as_bytes(),
                                    );
                                }
                                Err(why) => {
                                    write_json_err_strict_into(&mut http_resp_scratch, &why);
                                    net::finish_http_response(
                                        conn_idx,
                                        "400 Bad Request",
                                        "application/json",
                                        http_resp_scratch.as_bytes(),
                                    );
                                }
                            }
                            continue;
                        } else if act.eq_ignore_ascii_case("editor_open") {
                            let name = tools::extract_json_str(&payload, "name")
                                .unwrap_or_else(|| String::from("scratch.cs"));
                            let code =
                                tools::extract_json_str(&payload, "code").unwrap_or_default();
                            let is_asm = payload.contains("\"asm\":true")
                                || payload.contains("\"asm\": true")
                                || name.ends_with(".asm")
                                || name.ends_with(".s");
                            let mut s = shared.borrow_mut();
                            s.actions
                                .push(UiAction::OpenSnippetInEditor { name, code, is_asm });
                            s.notify();
                        } else if act.eq_ignore_ascii_case("editor_save") {
                            let mut s = shared.borrow_mut();
                            s.desktop.open_or_focus(desktop::AppId::Editor);
                            s.actions.push(UiAction::EditorSave);
                            s.notify();
                        } else if act.eq_ignore_ascii_case("editor_run") {
                            let mut s = shared.borrow_mut();
                            s.desktop.open_or_focus(desktop::AppId::Editor);
                            s.actions.push(UiAction::EditorRun);
                            s.notify();
                        } else if act.eq_ignore_ascii_case("system_tab") {
                            let tab_cow = extract_json_str_cow(&payload, "tab");
                            let tab_s = tab_cow.as_deref().unwrap_or("");
                            let tab = if tab_s.eq_ignore_ascii_case("general") {
                                system_ui::SystemTab::General
                            } else if tab_s.eq_ignore_ascii_case("appearance") {
                                system_ui::SystemTab::Appearance
                            } else if tab_s.eq_ignore_ascii_case("apps") {
                                system_ui::SystemTab::Apps
                            } else if tab_s.eq_ignore_ascii_case("keyboard") {
                                system_ui::SystemTab::Keyboard
                            } else if tab_s.eq_ignore_ascii_case("shortcuts") {
                                system_ui::SystemTab::Shortcuts
                            } else if tab_s.eq_ignore_ascii_case("installer") {
                                system_ui::SystemTab::Installer
                            } else if tab_s.eq_ignore_ascii_case("audio")
                                || tab_s.eq_ignore_ascii_case("sound")
                            {
                                system_ui::SystemTab::Audio
                            } else if tab_s.eq_ignore_ascii_case("network")
                                || tab_s.eq_ignore_ascii_case("wifi")
                            {
                                system_ui::SystemTab::Network
                            } else if tab_s.eq_ignore_ascii_case("vr")
                                || tab_s.eq_ignore_ascii_case("display")
                                || tab_s.eq_ignore_ascii_case("displays")
                            {
                                system_ui::SystemTab::Displays
                            } else if tab_s.eq_ignore_ascii_case("triage")
                                || tab_s.eq_ignore_ascii_case("hardware")
                            {
                                system_ui::SystemTab::Triage
                            } else {
                                system_ui::SystemTab::Storage
                            };
                            let input_opt = extract_json_str_cow(&payload, "input");
                            let disp_bundle = (tab == system_ui::SystemTab::Displays).then(|| {
                                (
                                    gpu_bridge::display_outputs_snapshot().map(Rc::new),
                                    Rc::new(vr_host::virtual_displays_summary()),
                                )
                            });
                            let mut s = shared.borrow_mut();
                            s.desktop.open_or_focus(desktop::AppId::Triage);
                            s.system_tab = tab;
                            if tab == system_ui::SystemTab::Triage && s.triage_report.is_empty() {
                                s.actions.push(ui::UiAction::RefreshTriage);
                            }
                            if let Some((disp_out, virt_disp)) = disp_bundle {
                                s.display_outputs = disp_out;
                                s.virtual_displays = virt_disp;
                            }
                            if tab == system_ui::SystemTab::Network {
                                match input_opt.as_deref() {
                                    Some(v) if v.eq_ignore_ascii_case("wifi_ssid") => {
                                        s.desktop.active_input = desktop::InputTarget::WifiSsid;
                                    }
                                    Some(v) if v.eq_ignore_ascii_case("wifi_passphrase") => {
                                        s.desktop.active_input =
                                            desktop::InputTarget::WifiPassphrase;
                                    }
                                    _ => {}
                                }
                            } else if matches!(
                                s.desktop.active_input,
                                desktop::InputTarget::WifiSsid
                                    | desktop::InputTarget::WifiPassphrase
                            ) {
                                s.desktop.active_input = desktop::InputTarget::None;
                            }
                            let _ = raise_builtin_window(&mut ui, desktop::AppId::Triage);
                            s.notify();
                        } else if act.eq_ignore_ascii_case("rtx_aurora") {
                            let frame =
                                tools::extract_json_u64(&payload, "frame").unwrap_or(24) as u32;
                            let _ = nvgpu_ui::render_aurora_frame(frame, true);
                            let body = desktop::format_desktop_state_json(&shared.borrow());
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                            continue;
                        } else if act.eq_ignore_ascii_case("repaint") {
                            let target = cover.as_mut().map_or(&mut ui, lock_screen::Cover::host);
                            repaint_full_cranpose(target, &mut hw_fb, false);
                            let body = desktop::format_desktop_state_json(&shared.borrow());
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                            continue;
                        }
                        input_triggered_render = true;
                    }
                    let body = desktop::format_desktop_state_json(&shared.borrow());
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        body.as_bytes(),
                    );
                }
                net::PendingHttpAction::DesktopControls { conn_idx } => {
                    // List what is on the screen, not what the last request changed.
                    let ui = cover.as_mut().map_or(&mut ui, lock_screen::Cover::host);
                    render_cranpose_frame(ui, &mut hw_fb, cursor_moved);
                    write_controls_json_into(&mut http_resp_scratch, &ui.controls());
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        http_resp_scratch.as_bytes(),
                    );
                }
                net::PendingHttpAction::VrPairApprove { conn_idx, code } => {
                    match vr_host::approve_pending_pairing(code) {
                        Ok(msg) => send_json_ok_message(&mut http_resp_scratch, conn_idx, &msg),
                        Err(err) => {
                            send_json_err(
                                &mut http_resp_scratch,
                                conn_idx,
                                "400 Bad Request",
                                &err,
                            );
                        }
                    }
                }
                net::PendingHttpAction::VrPairDeny { conn_idx } => {
                    match vr_host::deny_pending_pairing() {
                        Ok(msg) => send_json_ok_message(&mut http_resp_scratch, conn_idx, &msg),
                        Err(err) => {
                            send_json_err(
                                &mut http_resp_scratch,
                                conn_idx,
                                "400 Bad Request",
                                &err,
                            );
                        }
                    }
                }
                net::PendingHttpAction::VrSetStream { conn_idx, payload } => {
                    match vr_host::update_stream_config(&payload) {
                        Ok([saved, not_saved]) => {
                            net::finish_http_change(conn_idx, &saved, not_saved)
                        }
                        Err(err) => {
                            send_json_err(
                                &mut http_resp_scratch,
                                conn_idx,
                                "400 Bad Request",
                                &err,
                            );
                        }
                    }
                }
                net::PendingHttpAction::VrMenu { conn_idx } => {
                    let mut body = vr_host::menu_json();
                    body.push('\n');
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        body.as_bytes(),
                    );
                }
                net::PendingHttpAction::VrMenuRequest { conn_idx, payload } => {
                    match vr_host::apply_menu_request_json(&payload) {
                        Ok(mut body) => {
                            let menu = Rc::new(vr_host::local_menu_snapshot());
                            let mut s = shared.borrow_mut();
                            s.vr_menu = menu;
                            s.notify();
                            drop(s);
                            body.push('\n');
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                        Err(err) => {
                            send_json_err(
                                &mut http_resp_scratch,
                                conn_idx,
                                "400 Bad Request",
                                &err,
                            );
                        }
                    }
                }
                net::PendingHttpAction::VmSnapshotCapture { conn_idx, payload } => {
                    net_tasks.spawn_http(conn_idx, async move {
                        let asked = parse_vm_snapshot_capture_json(&payload);
                        svm::capture_linux_snapshot_http(
                            asked.name.as_str(),
                            asked.kernel.as_ref().map(|v| v.as_str()),
                            asked.initrd.as_ref().map(|v| v.as_str()),
                            asked.blk_ro.as_ref().map(|v| v.as_str()),
                            asked.mem_mib,
                            asked.timeout_ms,
                        )
                        .await
                    });
                }
                net::PendingHttpAction::VmSnapshotRestore { conn_idx, payload } => {
                    net_tasks.spawn_http(conn_idx, async move {
                        let asked = parse_vm_snapshot_restore_json(&payload);
                        svm::restore_linux_snapshot_http(
                            asked.name.as_str(),
                            asked.open_url.as_str(),
                            asked.open_file.as_str(),
                            asked.blk_ro.as_ref().map(|v| v.as_str()),
                            asked.disk_roundtrip,
                            asked.timeout_ms,
                        )
                        .await
                    });
                }
                net::PendingHttpAction::VmUefiBoot { conn_idx, payload } => {
                    let parsed = parse_vm_uefi_boot_json(&payload);
                    let role = if parsed.container {
                        svm_uefi::Role::Container
                    } else {
                        svm_uefi::Role::Desktop
                    };
                    let network = parsed
                        .network
                        .as_ref()
                        .map_or(Some(svm_uefi::GuestNetwork::Full), |s| {
                            svm_uefi::GuestNetwork::parse(s.as_str())
                        });
                    let Some(network) = network else {
                        net::finish_http_response(
                            conn_idx,
                            "400 Bad Request",
                            "application/json",
                            b"{\"ok\":false,\"error\":\"network is full, agent or none\"}\n",
                        );
                        continue;
                    };
                    let cfg = svm_uefi::UefiVmLaunchConfig {
                        firmware_path: parsed.firmware.map(|v| v.into_string()),
                        disk_spec: parsed.disk.map(|v| v.into_string()),
                        mem_mib: parsed.mem_mib,
                        max_ms: parsed.max_ms,
                        open_window: parsed.open_window,
                        title: parsed.title.map(|v| v.into_string()),
                        agent_mode: parsed.agent_mode || parsed.container,
                        role,
                        network,
                        processors: parsed.processors,
                        backing_override: None,
                        container_label: None,
                    };
                    // The guest runs beside the desktop, and `/vm/uefi/status` tells how it goes.
                    match svm_uefi::spawn_background(cfg) {
                        Ok(json) => net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            json.as_bytes(),
                        ),
                        Err(err) => {
                            write_json_debug_error_into(&mut http_resp_scratch, &err);
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                http_resp_scratch.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::ConfigStatus { conn_idx } => {
                    net_tasks.spawn_config_status(conn_idx)
                }
                net::PendingHttpAction::SystemConfig { conn_idx, payload } => {
                    match system_config::apply_json_patch(&payload) {
                        Ok(()) => {
                            shared.borrow_mut().notify();
                            net_tasks.refresh_config_status(conn_idx);
                        }
                        Err(err) => {
                            send_json_err(
                                &mut http_resp_scratch,
                                conn_idx,
                                "400 Bad Request",
                                &err,
                            );
                        }
                    }
                }
                net::PendingHttpAction::EndSession { conn_idx, request } => {
                    let body = session_end::remote(request);
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        body.as_bytes(),
                    );
                }
                net::PendingHttpAction::ContainersConfig { conn_idx, payload } => {
                    match system_config::apply_container_json(&payload) {
                        Ok(()) => {
                            disk_look::start();
                            shared.borrow_mut().notify();
                            net_tasks.refresh_config_status(conn_idx);
                        }
                        Err(err) => {
                            send_json_err(
                                &mut http_resp_scratch,
                                conn_idx,
                                "400 Bad Request",
                                &err,
                            );
                        }
                    }
                }
                net::PendingHttpAction::IntentsDefault { conn_idx, payload } => {
                    match intents::apply_default_json(&payload) {
                        Ok(mut body) => {
                            {
                                let mut s = shared.borrow_mut();
                                if !s.files.selected_path.is_empty() {
                                    let res =
                                        intents::resolve_for_path(&s.files.selected_path, None);
                                    s.files.intent_resolution = Some(res);
                                }
                                s.notify();
                            }
                            body.push('\n');
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                        Err(err) => {
                            send_json_err(
                                &mut http_resp_scratch,
                                conn_idx,
                                "400 Bad Request",
                                &err,
                            );
                        }
                    }
                }
                net::PendingHttpAction::FilesOpen { conn_idx, payload } => {
                    match intents::dispatch_open_json(&payload, &shared) {
                        Ok(mut body) => {
                            body.push('\n');
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                        Err(err) => {
                            send_json_err(
                                &mut http_resp_scratch,
                                conn_idx,
                                "400 Bad Request",
                                &err,
                            );
                        }
                    }
                }
                net::PendingHttpAction::AppSearch { conn_idx, query } => {
                    net_tasks.spawn_http_app_search(conn_idx, query);
                }
                net::PendingHttpAction::AppInstall { conn_idx, payload } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        app_installer::http_install(client, &payload);
                        shared.borrow_mut().notify();
                    }
                }
                net::PendingHttpAction::AppInstallStatus { conn_idx } => {
                    if let Some(client) = net::HttpClient::new(conn_idx) {
                        app_installer::answer_status(client);
                    }
                }
                net::PendingHttpAction::AppInstallCancel { conn_idx, payload } => {
                    let status = match parse_app_install_cancel_json(&payload) {
                        Ok(job_id) => match app_installer::cancel_install(job_id) {
                            Ok(msg) => {
                                write_app_install_cancel_ok_json_into(
                                    &mut http_resp_scratch,
                                    job_id,
                                    &msg,
                                );
                                "200 OK"
                            }
                            Err(e) => {
                                write_json_err_into(&mut http_resp_scratch, &e);
                                "409 Conflict"
                            }
                        },
                        Err(e) => {
                            write_json_err_into(&mut http_resp_scratch, e.message());
                            "400 Bad Request"
                        }
                    };
                    shared.borrow_mut().notify();
                    net::finish_http_response(
                        conn_idx,
                        status,
                        "application/json",
                        http_resp_scratch.as_bytes(),
                    );
                }
                net::PendingHttpAction::DisplaySetMode { conn_idx, payload } => {
                    let status = match parse_display_set_mode_json(&payload) {
                        Ok(req) => {
                            let name = req.name.as_str();
                            let pref = cranos_runtime::system_config::DisplayOutputPref {
                                name: String::from(name),
                                enabled: req.enabled,
                                width: req.width,
                                height: req.height,
                                millihz: req.millihz,
                                layout: req.layout,
                            };
                            let _ = system_config::apply_change(
                                system_config::ConfigChange::SetDisplayMode(pref),
                            );
                            match gpu_bridge::request_display_mode(
                                name,
                                req.enabled,
                                req.width,
                                req.height,
                                req.millihz,
                                req.layout,
                            ) {
                                Ok(()) => {
                                    write_display_set_mode_ok_json_into(
                                        &mut http_resp_scratch,
                                        name,
                                        req.width,
                                        req.height,
                                        req.millihz,
                                        req.layout,
                                    );
                                    "200 OK"
                                }
                                Err(e) => {
                                    write_json_err_into(&mut http_resp_scratch, &e);
                                    "400 Bad Request"
                                }
                            }
                        }
                        Err(e) => {
                            write_json_err_into(&mut http_resp_scratch, e);
                            "400 Bad Request"
                        }
                    };
                    shared.borrow_mut().notify();
                    net::finish_http_response(
                        conn_idx,
                        status,
                        "application/json",
                        http_resp_scratch.as_bytes(),
                    );
                }
                net::PendingHttpAction::VrLaunchGame { conn_idx, payload } => {
                    let status = match parse_vr_launch_game_json(&payload) {
                        Ok(req) => {
                            match vr_games::launch_vr_game(req.app_id.as_str(), req.eye_per_pass) {
                                Ok(msg) => {
                                    write_json_ok_message_into(&mut http_resp_scratch, &msg);
                                    "200 OK"
                                }
                                Err(e) => {
                                    write_json_err_into(&mut http_resp_scratch, &e);
                                    "400 Bad Request"
                                }
                            }
                        }
                        Err(e) => {
                            write_json_err_into(&mut http_resp_scratch, e);
                            "400 Bad Request"
                        }
                    };
                    shared.borrow_mut().notify();
                    net::finish_http_response(
                        conn_idx,
                        status,
                        "application/json",
                        http_resp_scratch.as_bytes(),
                    );
                }
            }
        }

        // Dispatch incoming bare-metal OpenAI HTTP API request when LLM is idle
        if active_api.is_none()
            && session.as_ref().is_some_and(|s| !s.is_busy())
            && let Some((conn_idx, req)) = net::take_pending_api_prompt()
            && net::is_api_conn_alive(conn_idx)
            && let Some(sess) = session.as_mut()
        {
            let (default_think, default_max) = {
                let s = shared.borrow();
                (s.thinking, s.max_gen_tokens)
            };
            let max_tok = req.max_tokens.unwrap_or(default_max).clamp(1, 4096);
            let (prompt_tokens, cached_tokens) =
                sess.start_openai_chat(&req, default_think, max_tok);
            let preview = req
                .messages
                .into_iter()
                .rev()
                .find(|m| !m.content.is_empty())
                .map(|m| m.content)
                .unwrap_or_default();
            {
                let mut s = shared.borrow_mut();
                if req.clear {
                    s.messages.clear();
                }
                s.desktop.open_or_focus(desktop::AppId::Chat);
                s.messages.push(ChatMessage {
                    is_user: true,
                    text: preview,
                    meta: String::new(),
                });
                s.messages.push(ChatMessage {
                    is_user: false,
                    text: String::new(),
                    meta: String::from("prefilling..."),
                });
                s.phase = sess.phase();
                s.perf = sess.metrics;
                s.request_scroll_to_bottom(true);
                s.notify();
            }
            api_req_seq = api_req_seq.wrapping_add(1);
            let req_id = format_prefix_u64("chatcmpl-cranos-", api_req_seq);
            let created = local_time::unix_or_built();
            let model = String::from(sess.model_name());
            let external_tools = matches!(req.tool_mode, openai::ToolMode::External { .. });
            let stream_ok = if req.stream {
                if net::begin_api_sse(conn_idx) {
                    let role_ev = openai::format_sse_role_chunk(&req_id, created, &model);
                    net::push_api_sse_chunk(conn_idx, role_ev.as_bytes());
                    true
                } else {
                    false
                }
            } else {
                true
            };
            if stream_ok {
                let max_stop_hold = compute_sse_max_hold(&req.stop, external_tools);
                active_api = Some(ActiveApiStream {
                    conn_idx,
                    req_id,
                    req_seq: api_req_seq,
                    created,
                    model,
                    stream: req.stream,
                    include_usage: req.include_usage,
                    return_token_ids: req.return_token_ids,
                    external_tools,
                    max_stop_hold,
                    stop: req.stop,
                    prompt_tokens,
                    cached_tokens,
                    raw_text: String::new(),
                    emitted_bytes: 0,
                    tool_calls: Vec::new(),
                    sent_tc_count: 0,
                });
            } else {
                sess.stop();
            }
        }

        // Refresh UI network summary and enforce active watchdog policy (explicit ESP and/or Slot B trial).
        let now_net = cpu::now_nanos();
        if now_net.saturating_sub(last_net_check_ns) >= 1_000_000_000 {
            last_net_check_ns = now_net;
            let active_watchdog_secs = hw_watchdog::active_timeout_secs();
            if active_watchdog_secs > 0 {
                watchdog_activity_ns = watchdog_activity_ns.max(net::last_remote_activity_ns());
                if session.as_ref().is_some_and(LlmSession::is_busy)
                    || active_model_load.is_active()
                {
                    watchdog_activity_ns = now_net;
                }
                let elapsed_s =
                    (now_net.saturating_sub(watchdog_activity_ns) / 1_000_000_000) as u32;
                match hw_watchdog::check_elapsed(elapsed_s) {
                    cranos_boot_info::watchdog::WatchdogDeadline::Expired => {
                        if !session_end::is_active() {
                            kprintln!(
                                "[watchdog] {}s unattended timeout expired -> rebooting to default OS",
                                active_watchdog_secs
                            );
                            hda::stop();
                            let _ = session_end::request(
                                Goal::Restart { entry: None },
                                Origin::Watchdog,
                            );
                        }
                        hw_watchdog::pet();
                    }
                    cranos_boot_info::watchdog::WatchdogDeadline::Remaining(left) => {
                        net::set_watchdog_left_s(left);
                        hw_watchdog::pet();
                    }
                    cranos_boot_info::watchdog::WatchdogDeadline::Disabled => {
                        net::set_watchdog_left_s(0);
                        hw_watchdog::pet();
                    }
                }
            } else {
                net::set_watchdog_left_s(0);
                hw_watchdog::pet();
            }
            let cur_net = net::summary_line();
            let link = net::desktop_link();
            let mut s = shared.borrow_mut();
            if s.sys.net_summary != cur_net || s.sys.link != link {
                s.sys.net_summary = cur_net;
                s.sys.link = link;
                s.notify();
            }
        }

        // Detect USB controller completion and hot-plugged / unplugged USB HID devices.
        let cur_usb_ctrls = xhci::controller_count();
        let cur_usb_hids = xhci::hid_device_count();
        if cur_usb_ctrls != last_usb_ctrls || cur_usb_hids != last_usb_hids {
            if cur_usb_hids > last_usb_hids {
                cursor_moved = true;
                hw_fb.draw_cursor(cursor_x as u32, cursor_y as u32);
            }
            last_usb_ctrls = cur_usb_ctrls;
            last_usb_hids = cur_usb_hids;
            let mut s = shared.borrow_mut();
            s.usb_hid_count = cur_usb_hids;
            write_input_summary_into(&mut s.sys.input_summary, cur_usb_ctrls, cur_usb_hids);
            s.notify();
        }

        // 1. Process hardware input events (USB xHCI, PS/2, COM1 serial)
        trace.dispatch();
        if shared
            .borrow_mut()
            .desktop
            .sync_active_native_window(ui.top_normal_window())
        {
            shared.borrow_mut().notify();
        }
        if let Some((_, ws)) = live_window::take_v2_pending_raise() {
            let _ = ui.raise_window_by_state(ws);
        }
        if let Some(ws) = live_window::take_pending_guest_raise() {
            let _ = ui.raise_window_by_state(ws);
        }
        let v2_active_wid = if cover.is_none() && !shared.borrow().desktop.has_popover() {
            ui.top_normal_window()
                .and_then(|(_, st)| st.and_then(live_window::v2_host_id_for_state))
                .and_then(|wid| {
                    let eff = live_window::resolve_v2_focus_target(wid)?;
                    if eff != wid
                        && let Some(ws) = live_window::v2_window_state(eff)
                    {
                        let _ = ui.raise_window_by_state(ws);
                    }
                    Some(eff)
                })
        } else {
            None
        };
        let now_guest_target = if let Some(v2_wid) = v2_active_wid {
            Some(v2_wid)
        } else if cover.is_none()
            && ui
                .active_window_state()
                .is_some_and(live_window::is_dedicated_guest_window)
            && shared.borrow().desktop.is_focused(desktop::AppId::Guest)
            && !shared.borrow().desktop.has_popover()
        {
            Some(cranos_runtime::focus_contract::HostWindowId(
                desktop::AppId::Guest.index() as u64 + 1,
            ))
        } else {
            None
        };
        // The guest window of a drag keeps the focus until the release, also when a panel opens
        // above it. A guest releases its buttons when it loses the focus. The release of the drag
        // would then reach the window a second time.
        let dragged = ui
            .pressed_window_state()
            .and_then(live_window::v2_host_id_for_state);
        if was_guest_target != now_guest_target
            && (dragged.is_none() || dragged != was_guest_target)
        {
            if let Some(old_wid) = was_guest_target {
                for (key, _) in key_tracker.release_for_blur(old_wid) {
                    if old_wid.0 >= 1000 {
                        live_window::release_v2_key(old_wid, key);
                    } else {
                        live_window::release_guest_key(key);
                    }
                }
            }
            live_window::set_v2_focus(v2_active_wid);
            was_guest_target = now_guest_target;
        }
        let mut first_action = None;
        let mut pointer_dirty = false;
        while let Some(keyed) = input::pop_key(polled_ns) {
            let (ev, repeat) = (keyed.event, keyed.repeat);
            let guest_key = input::guest_key(&keyed);
            let key_code = guest_key.as_ref().map_or(0, |key| key.id());
            if first_action.is_none()
                && matches!(
                    ev,
                    InputEvent::KeyDown { .. } | InputEvent::MouseButton { pressed: true, .. }
                )
            {
                first_action = Some(cranos_boot_info::timing::stamp());
            }
            watchdog_activity_ns = cpu::now_nanos();
            // The first key or click only turns the display on.
            let presses = matches!(
                ev,
                InputEvent::KeyDown { .. } | InputEvent::MouseButton { pressed: true, .. }
            );
            if idle.used(cpu::now_nanos()) && presses {
                input::stop_repeat();
                continue;
            }
            if let Some(cover) = &mut cover {
                if cover.takes(&keyed) {
                    input_triggered_render = true;
                    continue;
                }
                if let RoutedInput::Consumed(true) | RoutedInput::WheelConsumed(true) =
                    route_host_input(
                        cover.host(),
                        &keyed,
                        boot_info.fb.width,
                        boot_info.fb.height,
                        ui_scale,
                        &mut cursor_x,
                        &mut cursor_y,
                        &mut cursor_moved,
                        &mut pointer_dirty,
                    )
                {
                    input_triggered_render = true;
                }
                continue;
            }
            #[cfg(feature = "desktop-demo")]
            if let Some(ref mut d_ui) = demo_ui {
                if matches!(
                    ev,
                    InputEvent::KeyDown {
                        key: KeyCode::Escape,
                        ..
                    } | InputEvent::KeyDown {
                        key: KeyCode::F10,
                        shift: true,
                        ..
                    }
                ) {
                    close_demo_session(&mut demo_ui, &mut ui, &mut hw_fb, cursor_moved);
                    pointer_dirty = false;
                    input_triggered_render = true;
                    continue;
                }
                match route_host_input(
                    d_ui,
                    &keyed,
                    boot_info.fb.width,
                    boot_info.fb.height,
                    ui_scale,
                    &mut cursor_x,
                    &mut cursor_y,
                    &mut cursor_moved,
                    &mut pointer_dirty,
                ) {
                    RoutedInput::Consumed(dirty) | RoutedInput::WheelConsumed(dirty) => {
                        input_triggered_render |= dirty;
                    }
                    RoutedInput::UnhandledKeyDown { .. } => {}
                }
                continue;
            }
            let delete_was_held = delete_held;
            match ev {
                InputEvent::KeyDown {
                    key: KeyCode::Delete,
                    ..
                } => delete_held = true,
                InputEvent::KeyUp {
                    key: KeyCode::Delete,
                } => delete_held = false,
                _ => {}
            }
            if let InputEvent::KeyDown {
                key,
                shift,
                ctrl,
                alt,
            } = ev
            {
                let asked = shared.borrow().desktop.end_dialog;
                if key == KeyCode::Delete && ctrl && alt {
                    // Each new press goes one step on, so a computer without a pointer can do it. A
                    // held key repeats its down event. Such a repeat confirms nothing.
                    let next = match asked {
                        Some(goal) => (!delete_was_held).then_some(UiAction::EndSession(goal)),
                        None if session_end::is_active() => {
                            let next = UiAction::EndAnyway(session_end::SESSION);
                            (!delete_was_held && session_end::panel_was_read()).then_some(next)
                        }
                        None => Some(UiAction::AskEnd(Goal::Restart { entry: None })),
                    };
                    shared.borrow_mut().actions.extend(next);
                    input_triggered_render = true;
                    continue;
                }
                let waits = |d: &desktop::DesktopState| {
                    d.link_question.is_some() || d.memory_question.is_some()
                };
                if asked.is_some() || waits(&shared.borrow().desktop) {
                    // Only Escape has a meaning here. No other key reaches a program.
                    if key == KeyCode::Escape {
                        let mut s = shared.borrow_mut();
                        s.desktop.close_popovers();
                        s.notify();
                        input_triggered_render = true;
                    }
                    continue;
                }
                let recording_hk = shared.borrow().hotkey_recording_id.clone();
                if let Some(rec_id) = recording_hk {
                    if repeat {
                        continue;
                    }
                    if key == KeyCode::Escape {
                        shared
                            .borrow_mut()
                            .actions
                            .push(UiAction::HotkeyCancelRecord);
                        input_triggered_render = true;
                        continue;
                    }
                    if let Some(key_tok) = key.hotkey_name() {
                        let mods = cranos_runtime::hotkeys::HotkeyModifiers {
                            ctrl,
                            alt,
                            shift,
                            meta: input::meta_pressed(),
                        };
                        if let Ok(chord) = cranos_runtime::hotkeys::HotkeyChord::new(mods, key_tok)
                        {
                            let hks = system_config::effective_hotkeys();
                            if let Some(mut cur) = hks.into_iter().find(|h| h.id == rec_id) {
                                cur.chord = chord;
                                let mut s = shared.borrow_mut();
                                s.hotkey_recording_id = None;
                                s.actions.push(UiAction::UpdateConfig(
                                    system_config::ConfigChange::SetHotkey(cur),
                                ));
                                s.notify();
                                input_triggered_render = true;
                                continue;
                            }
                        }
                    }
                }
                let v2_focused_wid = if !shared.borrow().desktop.has_popover() {
                    ui.top_normal_window()
                        .and_then(|(_, st)| st.and_then(live_window::v2_host_id_for_state))
                        .and_then(live_window::resolve_v2_focus_target)
                } else {
                    None
                };
                let guest_focused = v2_focused_wid.is_some()
                    || (ui
                        .active_window_state()
                        .is_some_and(live_window::is_dedicated_guest_window)
                        && shared.borrow().desktop.is_focused(desktop::AppId::Guest)
                        && !shared.borrow().desktop.has_popover());
                let focus_snap = {
                    let s = shared.borrow();
                    let foc = s.desktop.focused();
                    let target = v2_focused_wid.or_else(|| {
                        foc.map(|id| {
                            cranos_runtime::focus_contract::HostWindowId(id.index() as u64 + 1)
                        })
                    });
                    cranos_runtime::focus_contract::FocusSnapshot {
                        focused_window: target,
                        effective_target: target,
                        owning_run: None,
                        owning_app: None,
                        focused_label: None,
                        is_guest: guest_focused,
                        menu_owner: None,
                        focus_gen: s.desktop.focus_gen,
                        menu_rev: cranpose::menu_host::revision(),
                        has_host_popover: s.desktop.has_popover(),
                        capabilities: Default::default(),
                    }
                };
                // 1. Unified host-reserved global hotkeys run FIRST under explicit `intercept_in_guest`
                //    policy, recording `HostIntercepted` so repeats are suppressed and KeyUp is consumed.
                if let Some(key_tok) = key.hotkey_name() {
                    let mods = cranos_runtime::hotkeys::HotkeyModifiers {
                        ctrl,
                        alt,
                        shift,
                        meta: input::meta_pressed(),
                    };
                    let matched = system_config::effective_hotkeys()
                        .into_iter()
                        .find(|h| h.chord.matches(mods, &key_tok));
                    // The press of a repeat can be the end of the record of this shortcut.
                    if matched.is_some() && repeat && !key_tracker.is_held(key_code) {
                        continue;
                    }
                    if let Some(binding) = matched {
                        let decision = key_tracker.on_key_down(
                            cranos_runtime::focus_contract::KeyDownInput {
                                key_code,
                                is_repeat: key_code != 0 && key_tracker.is_held(key_code),
                                matches_host_global: true,
                                one_shot_global: true,
                                intercept_in_guest: binding.intercept_in_guest,
                                matches_focused_menu_shortcut: false,
                            },
                            &focus_snap,
                        );
                        if decision
                            == cranos_runtime::focus_contract::KeyDownDecision::InvokeHostGlobal
                        {
                            let mut s = shared.borrow_mut();
                            match binding.action {
                                cranos_runtime::hotkeys::HotkeyAction::Screenshot => {
                                    s.actions.push(UiAction::TriggerScreenshot);
                                }
                                cranos_runtime::hotkeys::HotkeyAction::OpenLauncher => {
                                    s.desktop.toggle_launcher();
                                    s.notify();
                                }
                                cranos_runtime::hotkeys::HotkeyAction::ToggleLayout => {
                                    s.actions.push(UiAction::ToggleLayout);
                                }
                                cranos_runtime::hotkeys::HotkeyAction::ToggleClipboard => {
                                    s.desktop.toggle_clipboard();
                                    s.notify();
                                }
                                cranos_runtime::hotkeys::HotkeyAction::SwitchKeyboard => {
                                    input::next_layout();
                                }
                                cranos_runtime::hotkeys::HotkeyAction::LockScreen => {
                                    s.actions.push(UiAction::LockScreen);
                                }
                                cranos_runtime::hotkeys::HotkeyAction::OpenBuiltin(b) => {
                                    s.actions.push(
                                        desktop::AppId::from_builtin_boot_app(b)
                                            .map_or(UiAction::OpenAppInstaller, UiAction::WinOpen),
                                    );
                                }
                                cranos_runtime::hotkeys::HotkeyAction::LaunchApp(app_id) => {
                                    s.actions.push(UiAction::LaunchAppRecord(app_id));
                                }
                            }
                            input_triggered_render = true;
                            continue;
                        } else if decision
                            == cranos_runtime::focus_contract::KeyDownDecision::Swallow
                        {
                            continue;
                        }
                    }
                }
                // 2. App-registered Cranpose `GlobalShortcut`s run only when not shadowed by a guest
                //    (or for explicit host-intercepted chords), never firing twice on PrintScreen.
                if let Some(ckey) = cranpose_host::keycode_to_cranpose_key(key) {
                    let cmods = cranpose_ui::Modifiers {
                        shift,
                        ctrl,
                        alt,
                        meta: input::meta_pressed(),
                    };
                    let sc = cranpose::menu_host::KeyShortcut::new(ckey, cmods);
                    let registered = cranpose::menu_host::shortcuts()
                        .iter()
                        .any(|s| s.shortcut == sc);
                    if registered {
                        let intercept_guest = matches!(key, KeyCode::PrintScreen);
                        let decision = key_tracker.on_key_down(
                            cranos_runtime::focus_contract::KeyDownInput {
                                key_code,
                                is_repeat: key_code != 0 && key_tracker.is_held(key_code),
                                matches_host_global: true,
                                one_shot_global: true,
                                intercept_in_guest: intercept_guest,
                                matches_focused_menu_shortcut: false,
                            },
                            &focus_snap,
                        );
                        if decision
                            == cranos_runtime::focus_contract::KeyDownDecision::InvokeHostGlobal
                            && cranpose::menu_host::dispatch_shortcut(sc)
                        {
                            shared.borrow_mut().notify();
                            input_triggered_render = true;
                            continue;
                        } else if decision
                            == cranos_runtime::focus_contract::KeyDownDecision::Swallow
                        {
                            continue;
                        }
                    }
                }
                if matches!(key, KeyCode::Escape)
                    && !ctrl
                    && !alt
                    && !shift
                    && !shared.borrow().desktop.has_popover()
                    && !live_window::has_grabbing_v2_popup()
                    && let Some(fs_wid) = ui
                        .top_normal_window()
                        .and_then(|(_, st)| st.and_then(live_window::v2_host_id_for_state))
                        .and_then(live_window::resolve_v2_focus_target)
                        .filter(|&wid| live_window::is_v2_window_fullscreen(wid))
                {
                    let decision = key_tracker.on_key_down(
                        cranos_runtime::focus_contract::KeyDownInput {
                            key_code,
                            is_repeat: key_code != 0 && key_tracker.is_held(key_code),
                            matches_host_global: true,
                            one_shot_global: true,
                            intercept_in_guest: true,
                            matches_focused_menu_shortcut: false,
                        },
                        &focus_snap,
                    );
                    if decision == cranos_runtime::focus_contract::KeyDownDecision::InvokeHostGlobal
                        && live_window::exit_v2_fullscreen(fs_wid)
                    {
                        shared.borrow_mut().notify();
                        input_triggered_render = true;
                        continue;
                    } else if decision == cranos_runtime::focus_contract::KeyDownDecision::Swallow {
                        continue;
                    }
                }
                if key_code != 0 {
                    let _ = key_tracker.on_key_down(
                        cranos_runtime::focus_contract::KeyDownInput {
                            key_code,
                            is_repeat: key_tracker.is_held(key_code),
                            matches_host_global: false,
                            one_shot_global: false,
                            intercept_in_guest: false,
                            matches_focused_menu_shortcut: false,
                        },
                        &focus_snap,
                    );
                }
            }
            if let InputEvent::KeyUp { .. } = ev
                && key_code != 0
            {
                match key_tracker.on_key_up(key_code) {
                    cranos_runtime::focus_contract::KeyUpDecision::Swallow => continue,
                    cranos_runtime::focus_contract::KeyUpDecision::DeliverToGuest(wid) => {
                        if wid.0 >= 1000 {
                            live_window::release_v2_key(wid, key_code);
                        } else {
                            live_window::release_guest_key(key_code);
                        }
                        continue;
                    }
                    cranos_runtime::focus_contract::KeyUpDecision::DeliverToNative(_) => {}
                }
            }
            // The open launcher takes the keys before every window.
            if let InputEvent::KeyDown {
                key,
                shift,
                ctrl,
                alt,
            } = ev
                && !(repeat && key == KeyCode::Enter)
                && launcher::key(&shared, key, shift, ctrl, alt)
            {
                input_triggered_render = true;
                continue;
            }
            if let Some(guest_key) = &guest_key {
                let pressed = matches!(ev, InputEvent::KeyDown { .. });
                let v2_wid = if !shared.borrow().desktop.has_popover() {
                    ui.top_normal_window()
                        .and_then(|(_, st)| st.and_then(live_window::v2_host_id_for_state))
                        .and_then(live_window::resolve_v2_focus_target)
                } else {
                    None
                };
                if let Some(wid) = v2_wid
                    && if pressed {
                        live_window::press_v2_key(wid, guest_key)
                    } else {
                        live_window::release_v2_key(wid, key_code)
                    }
                {
                    continue;
                }
                if ui
                    .active_window_state()
                    .is_some_and(live_window::is_dedicated_guest_window)
                    && if pressed {
                        live_window::press_guest_key(&shared.borrow().desktop, guest_key)
                    } else {
                        live_window::release_guest_key(key_code)
                    }
                {
                    continue;
                }
            }
            if let InputEvent::KeyDown { key, .. } = ev
                && repeat
                && !takes_repeat(&shared.borrow(), key)
            {
                continue;
            }
            if let InputEvent::ModifiersChanged { .. } = ev {
                live_window::change_modifiers(ui.pressed_window_state().is_some());
            }
            if let InputEvent::KeyDown {
                key: KeyCode::Char('t' | 'T'),
                ctrl: true,
                alt: true,
                ..
            } = ev
            {
                shared
                    .borrow_mut()
                    .actions
                    .push(UiAction::WinOpen(desktop::AppId::Terminal));
                input_triggered_render = true;
                continue;
            }
            if let InputEvent::KeyDown {
                key: KeyCode::Tab,
                ctrl: false,
                alt: false,
                ..
            } = ev
            {
                let mut s = shared.borrow_mut();
                if s.desktop.is_focused(desktop::AppId::Triage)
                    && matches!(
                        s.desktop.active_input,
                        desktop::InputTarget::WifiSsid | desktop::InputTarget::WifiPassphrase
                    )
                    && !s.wifi.open_network
                {
                    s.desktop.active_input = match s.desktop.active_input {
                        desktop::InputTarget::WifiSsid => desktop::InputTarget::WifiPassphrase,
                        _ => desktop::InputTarget::WifiSsid,
                    };
                    s.caret_visible = true;
                    s.notify();
                    input_triggered_render = true;
                    continue;
                }
            }
            if let InputEvent::MouseButton { button, pressed } = ev {
                let lx = cursor_x / ui_scale;
                let ly = cursor_y / ui_scale;
                if live_window::intercept_grabbing_popup_mouse_button(button, pressed, lx, ly) {
                    input_triggered_render = true;
                    continue;
                }
            }
            // Return and Space go to the newest of both, the ring or a text field.
            let field = shared.borrow().desktop.active_input;
            let new_field = field != ring_field && field != desktop::InputTarget::None;
            if new_field || matches!(ev, InputEvent::MouseButton { pressed: true, .. }) {
                ui.hide_ring();
            }
            ring_field = field;
            let reader = match ev {
                InputEvent::KeyDown { key, .. } => key_reader(&ui, &shared.borrow(), key),
                _ => KeyReader::Cranpose,
            };
            if let InputEvent::KeyDown { .. } | InputEvent::MouseButton { .. } = ev {
                // The key can open the menu of this control. The pointer can be far away from it.
                let presses = matches!(
                    ev,
                    InputEvent::KeyDown {
                        key: KeyCode::Enter | KeyCode::Char(' '),
                        ..
                    }
                ) && reader == KeyReader::Cranpose
                    && cranpose_ui::keyboard_focus_visible();
                let ring = if presses {
                    ui.controls().into_iter().find(|control| control.focused)
                } else {
                    None
                };
                shared.borrow_mut().ring_place =
                    ring.map(|control| (control.x, control.y + control.h));
            }
            let routed = match ev {
                InputEvent::KeyDown {
                    key,
                    shift,
                    ctrl,
                    alt,
                } if reader == KeyReader::Window => {
                    ui.set_modifiers(Modifiers {
                        shift,
                        ctrl,
                        alt,
                        meta: ui.modifiers().meta,
                    });
                    RoutedInput::UnhandledKeyDown { key, ctrl, alt }
                }
                InputEvent::KeyDown { .. } if reader == KeyReader::Nobody => {
                    RoutedInput::Consumed(false)
                }
                _ => route_host_input(
                    &mut ui,
                    &keyed,
                    boot_info.fb.width,
                    boot_info.fb.height,
                    ui_scale,
                    &mut cursor_x,
                    &mut cursor_y,
                    &mut cursor_moved,
                    &mut pointer_dirty,
                ),
            };
            match routed {
                RoutedInput::Consumed(dirty) => {
                    input_triggered_render |= dirty;
                }
                RoutedInput::WheelConsumed(consumed) => {
                    input_triggered_render |= consumed;
                    if consumed {
                        let chat_scroll = shared.borrow().win_scrolls[desktop::AppId::Chat.index()];
                        if let Some(st) = chat_scroll {
                            let max = st.max_value();
                            let val = st.value_non_reactive();
                            shared.borrow_mut().pin_to_bottom = (max - val) <= 36.0;
                        }
                    }
                    if power::snapshot().is_hypervisor {
                        let s = shared.borrow();
                        let foc = s.desktop.focused();
                        let val = foc
                            .and_then(|id| s.win_scrolls[id.index()])
                            .map_or(-1.0, |st| st.value_non_reactive());
                        kprintln!(
                            "[cranpose-host] wheel consumed={} focused={:?} scroll_y={:.1}",
                            consumed,
                            foc,
                            val
                        );
                    }
                }
                RoutedInput::UnhandledKeyDown { key, ctrl, alt } => {
                    input_triggered_render = true;
                    let (in_chooser, in_triage, active_input) = {
                        let s = shared.borrow();
                        (
                            s.desktop.is_focused(desktop::AppId::Models),
                            s.desktop.is_focused(desktop::AppId::Triage),
                            s.desktop.active_input,
                        )
                    };
                    let in_triage_text = in_triage && active_input != desktop::InputTarget::None;
                    let moves = matches!(
                        key,
                        KeyCode::Up | KeyCode::Down | KeyCode::PageUp | KeyCode::PageDown
                    );
                    // A field gets the typed letter. The shortcuts below compare the Latin one.
                    match keyed.shortcut(key) {
                        // Files knows Enter and Escape for a name.
                        _ if (moves || !repeat)
                            && files_ui::key(&shared, key, ctrl, alt, ui.modifiers().shift) => {}
                        // The field with the focus comes first. The page gets Home and End only without one.
                        _ if fields::key(&shared, key, ui.modifiers().shift, ctrl, alt) => {}
                        _ if repeat && !moves => {}
                        KeyCode::F9 => {
                            shared.borrow_mut().actions.push(UiAction::ToggleTriage);
                        }
                        KeyCode::F5 => {
                            shared
                                .borrow_mut()
                                .actions
                                .push(UiAction::CyclePowerProfile);
                        }
                        KeyCode::F7 => {
                            let mut s = shared.borrow_mut();
                            if s.desktop.is_focused(desktop::AppId::Models) && s.sys.has_model {
                                s.actions.push(UiAction::CloseModelChooser);
                            } else {
                                s.actions.push(UiAction::OpenModelChooser);
                            }
                        }
                        KeyCode::F8 => {
                            shared.borrow_mut().actions.push(UiAction::ToggleRing0);
                        }
                        KeyCode::PageUp => {
                            shared.borrow_mut().scroll_by(-260.0);
                        }
                        KeyCode::PageDown => {
                            shared.borrow_mut().scroll_by(260.0);
                        }
                        KeyCode::Escape if shared.borrow().desktop.has_popover() => {
                            let mut s = shared.borrow_mut();
                            s.desktop.close_popovers();
                            s.notify();
                        }
                        KeyCode::Up if in_triage && !in_triage_text => {
                            shared.borrow_mut().scroll_by(-90.0);
                        }
                        KeyCode::Down if in_triage && !in_triage_text => {
                            shared.borrow_mut().scroll_by(90.0);
                        }
                        KeyCode::Home if in_triage && !in_triage_text => {
                            shared.borrow_mut().scroll_to_top();
                        }
                        KeyCode::End if in_triage && !in_triage_text => {
                            shared
                                .borrow_mut()
                                .scroll_app_to_end(desktop::AppId::Triage);
                        }
                        KeyCode::Escape if in_triage && !in_triage_text => {
                            shared.borrow_mut().actions.push(UiAction::ToggleTriage);
                        }
                        KeyCode::Char('r' | 'R')
                            if in_triage && !in_triage_text && !ctrl && !alt =>
                        {
                            shared.borrow_mut().actions.push(UiAction::RefreshTriage);
                        }
                        _ if in_triage && !in_triage_text => {}
                        KeyCode::Char(c @ '1'..='9') if in_chooser && !ctrl && !alt => {
                            let idx = (c as usize) - ('1' as usize);
                            let mut s = shared.borrow_mut();
                            if idx < s.discovered_models.len() {
                                s.actions.push(UiAction::LoadModel(idx));
                            }
                        }
                        KeyCode::Char('r' | 'R') if in_chooser && !ctrl && !alt => {
                            shared.borrow_mut().actions.push(UiAction::RescanModels);
                        }
                        KeyCode::Escape if in_chooser => {
                            let mut s = shared.borrow_mut();
                            if s.loading_progress.is_some() {
                                s.actions.push(UiAction::StopGeneration);
                            } else if s.sys.has_model {
                                s.actions.push(UiAction::CloseModelChooser);
                            }
                        }
                        _ if in_chooser => {}
                        KeyCode::Char(c) if ctrl && (c == 'c' || c == 'C') => {
                            if !keyed.stop_consumed {
                                shared.borrow_mut().actions.push(UiAction::StopGeneration);
                            }
                        }
                        KeyCode::Char('f' | 'F')
                            if ctrl
                                && shared.borrow().desktop.is_focused(desktop::AppId::Files) =>
                        {
                            let mut s = shared.borrow_mut();
                            s.desktop.active_input = desktop::InputTarget::FilesSearch;
                            s.notify();
                        }
                        KeyCode::Char(c) if ctrl && (c == 'l' || c == 'L') => {
                            if active_input == desktop::InputTarget::TerminalCmd {
                                shared
                                    .borrow_mut()
                                    .actions
                                    .push(UiAction::TerminalExec(String::from("clear")));
                            } else {
                                shared.borrow_mut().actions.push(UiAction::ClearChat);
                            }
                        }
                        KeyCode::Up => {
                            shared.borrow_mut().scroll_by(-90.0);
                        }
                        KeyCode::Down => {
                            shared.borrow_mut().scroll_by(90.0);
                        }
                        KeyCode::Home => {
                            shared.borrow_mut().scroll_to_top();
                        }
                        KeyCode::End => {
                            let focused = shared.borrow().desktop.focused();
                            if let Some(fid) = focused {
                                shared.borrow_mut().scroll_app_to_end(fid);
                            }
                        }
                        KeyCode::Enter => match active_input {
                            desktop::InputTarget::ChatDraft => {
                                let draft = shared.borrow().draft.clone();
                                if !draft.trim().is_empty() {
                                    shared
                                        .borrow_mut()
                                        .actions
                                        .push(UiAction::SendPrompt(draft));
                                }
                            }
                            desktop::InputTarget::KiwixQuery => {
                                shared.borrow_mut().actions.push(UiAction::KiwixSearch);
                            }
                            desktop::InputTarget::FilesSearch => {
                                shared.borrow_mut().actions.push(UiAction::FilesQuery);
                            }
                            desktop::InputTarget::FilesName | desktop::InputTarget::EditorBody => {}
                            desktop::InputTarget::EditorName => {
                                shared.borrow_mut().actions.push(UiAction::EditorSave);
                            }
                            desktop::InputTarget::WebQuery => {
                                shared.borrow_mut().actions.push(UiAction::WebGo);
                            }
                            desktop::InputTarget::TerminalCmd => {
                                let mut s = shared.borrow_mut();
                                match s.terminal.take_submission() {
                                    Some(Ok(cmd)) => s.actions.push(UiAction::TerminalExec(cmd)),
                                    Some(Err(())) => s.actions.push(UiAction::TerminalOverflow),
                                    None => {}
                                }
                            }
                            desktop::InputTarget::WifiSsid
                            | desktop::InputTarget::WifiPassphrase => {
                                shared.borrow_mut().actions.push(UiAction::WifiConnect);
                            }
                            desktop::InputTarget::ContainerLabel => {
                                shared
                                    .borrow_mut()
                                    .actions
                                    .push(UiAction::SaveContainerDraft);
                            }
                            desktop::InputTarget::InstallerQuery => {
                                shared.borrow_mut().actions.push(UiAction::InstallerSearch);
                            }
                            desktop::InputTarget::None => {
                                let mut s = shared.borrow_mut();
                                if s.desktop.is_focused(desktop::AppId::Files)
                                    && let Some(open) = s.files.open_selected()
                                {
                                    s.actions.push(open);
                                }
                            }
                        },
                        KeyCode::Escape if files_ui::leave(&shared) => {}
                        KeyCode::Escape => {
                            let mut s = shared.borrow_mut();
                            if s.desktop.active_input == desktop::InputTarget::WifiPassphrase {
                                s.wifi.clear_passphrase();
                                s.desktop.active_input = desktop::InputTarget::None;
                                s.notify();
                            } else if matches!(
                                s.desktop.active_input,
                                desktop::InputTarget::WifiSsid
                                    | desktop::InputTarget::ContainerLabel
                                    | desktop::InputTarget::InstallerQuery
                            ) {
                                s.desktop.active_input = desktop::InputTarget::None;
                                s.notify();
                            } else if !keyed.stop_consumed {
                                s.actions.push(UiAction::StopGeneration);
                            }
                        }
                        KeyCode::F1 => {
                            shared.borrow_mut().actions.push(UiAction::ToggleThinking);
                        }
                        KeyCode::F2 => {
                            shared.borrow_mut().actions.push(UiAction::RunBenchmark);
                        }
                        KeyCode::F3 => {
                            shared.borrow_mut().actions.push(UiAction::ClearChat);
                        }
                        KeyCode::F4 => {
                            shared.borrow_mut().actions.push(UiAction::CycleLoopCd);
                        }
                        KeyCode::F6 => {
                            shared.borrow_mut().actions.push(UiAction::ToggleTools);
                        }
                        _ => {}
                    }
                }
            }
        }
        // Coalesce cursor hover/drag updates once per event batch and honor the returned dirty flag.
        let _ = input::take_live_pointer_delta();
        fb::sync_live_cursor(cursor_x as u32, cursor_y as u32);
        if pointer_dirty {
            let lx = cursor_x / ui_scale;
            let ly = cursor_y / ui_scale;
            let top_ui = cover.as_mut().map_or(&mut ui, lock_screen::Cover::host);
            #[cfg(feature = "desktop-demo")]
            let moved_dirty = match &mut demo_ui {
                Some(demo) if !lock_screen::is_shown() => demo.pointer_move(lx, ly),
                _ => top_ui.pointer_move(lx, ly),
            };
            #[cfg(not(feature = "desktop-demo"))]
            let moved_dirty = top_ui.pointer_move(lx, ly);
            input_triggered_render |= moved_dirty;
        }
        if cursor_moved || fb::is_live_cursor_active() {
            cursor_moved = true;
            #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
            let demo_is_gpu = demo_ui.as_ref().is_some_and(demo_host::DemoSession::is_gpu);
            #[cfg(not(all(feature = "desktop-demo", feature = "wgpu-custom")))]
            let demo_is_gpu = false;
            if demo_is_gpu {
                #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
                hw_fb.draw_cursor_direct(cursor_x as u32, cursor_y as u32, false);
            } else {
                hw_fb.draw_cursor(cursor_x as u32, cursor_y as u32);
            }
        }

        let keyboard = input::keyboard_status();
        if shared.borrow().desktop.keyboard != keyboard {
            let mut s = shared.borrow_mut();
            s.desktop.keyboard = keyboard;
            s.notify();
            input_triggered_render = true;
        }
        let response = first_action.filter(|_| input_triggered_render);
        // 2. Apply committed HTTP/async tool effects, then drain UI actions.
        let mut need_full_repaint = false;
        let mut hold_static_canvas = false;
        apply_tool_completions(
            &shared,
            &mut need_full_repaint,
            &mut hold_static_canvas,
            &mut input_triggered_render,
        );
        let pending_actions: Vec<UiAction> = core::mem::take(&mut shared.borrow_mut().actions);
        for action in pending_actions {
            input_triggered_render = true;
            match action {
                UiAction::RunRamScript(path) => {
                    if let Some(src) = cranscript::ram_read(&path) {
                        match cranscript::run_script(&src, None) {
                            Ok(r) => {
                                kprintln!(
                                    "[ram-app] {} -> {} ({}us)",
                                    path,
                                    r.return_val,
                                    r.elapsed_us
                                );
                                if r.drew_canvas {
                                    need_full_repaint = true;
                                    hold_static_canvas = !r.interactive_canvas;
                                }
                            }
                            Err(e) => {
                                kprintln!("[ram-app] {} error: {}", path, e.message);
                                if e.drew_canvas {
                                    need_full_repaint = true;
                                    hold_static_canvas = false;
                                }
                            }
                        }
                    }
                }
                UiAction::SendPrompt(text) => {
                    if !session.as_ref().is_some_and(LlmSession::is_busy) {
                        shared
                            .borrow_mut()
                            .desktop
                            .open_or_focus(desktop::AppId::Chat);
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Chat);
                        let max_tok = shared.borrow().max_gen_tokens;
                        start_prompt(&shared, &mut session, text, false, false, max_tok);
                    }
                }
                UiAction::ApproveClipboard(binding, shown) => {
                    let now = cpu::now_nanos();
                    let msg = match clipboard::approve_container(binding, Some(shown)) {
                        Ok((g, label)) => format_clipboard_sent(g, &label),
                        Err(e) => join2("Clipboard: ", e),
                    };
                    let mut sh = shared.borrow_mut();
                    sh.desktop.show_toast(msg, now);
                    sh.notify();
                }
                UiAction::ToggleContainerClipboardPolicy(binding) => {
                    let now = cpu::now_nanos();
                    if let Some((pol, label)) = clipboard::toggle_container_policy(binding) {
                        let mut sh = shared.borrow_mut();
                        sh.desktop.show_toast(
                            match pol {
                                cranos_runtime::clipboard::ClipboardPolicy::Auto => {
                                    join2(&label, " reads the clipboard without a question")
                                }
                                cranos_runtime::clipboard::ClipboardPolicy::Manual => {
                                    join2(&label, " gets the clipboard only from you")
                                }
                            },
                            now,
                        );
                        sh.notify();
                    }
                }
                UiAction::SelectClipboardEntry(generation) => {
                    let now = cpu::now_nanos();
                    if clipboard::select_history(generation).is_some() {
                        let mut sh = shared.borrow_mut();
                        sh.desktop
                            .show_toast(String::from("The clipboard holds this text again"), now);
                        sh.notify();
                    }
                }
                UiAction::DeleteClipboardEntry(generation) => {
                    if clipboard::remove_history(generation) {
                        shared.borrow_mut().notify();
                    }
                }
                UiAction::ClearClipboard => {
                    let now = cpu::now_nanos();
                    clipboard::clear_history();
                    let mut sh = shared.borrow_mut();
                    sh.desktop
                        .show_toast(String::from("Clipboard cleared"), now);
                    sh.notify();
                }
                UiAction::SetAudioConfig(audio_cfg) => {
                    let now = cpu::now_nanos();
                    match audio::apply_config(audio_cfg) {
                        Ok(applied) => {
                            let label = if applied.muted {
                                String::from("Audio muted")
                            } else {
                                format_audio_toast(applied.volume_pct, applied.output_sink.label())
                            };
                            let mut sh = shared.borrow_mut();
                            sh.desktop.show_toast(label, now);
                            sh.notify();
                        }
                        Err(err) => {
                            let mut sh = shared.borrow_mut();
                            sh.desktop
                                .show_toast(join2("The sound setting did not change: ", &err), now);
                            sh.notify();
                        }
                    }
                }
                UiAction::PlayAudioTestChime => {
                    let now = cpu::now_nanos();
                    let ok = audio::play_test_chime();
                    let mut sh = shared.borrow_mut();
                    sh.desktop.show_toast(
                        String::from(if ok {
                            "Played the test sound"
                        } else {
                            "The sound is off or has no output"
                        }),
                        now,
                    );
                    sh.notify();
                }
                UiAction::SetPowerProfile(name) => {
                    let prof = match name {
                        "Quiet" => power::PowerProfile::Quiet,
                        "Turbo" => power::PowerProfile::Turbo,
                        _ => power::PowerProfile::Auto,
                    };
                    power::set_profile(prof);
                    let mut s = shared.borrow_mut();
                    set_str_in_place(&mut s.power_label, prof.label());
                    s.thermal_pill = power::format_header_pill();
                    s.notify();
                }
                UiAction::StopGeneration => {
                    input::clear_live_cancel();
                    let _ = active_model_load.cancel(&shared, "Model load cancelled");
                    if let Some(sess) = session.as_mut() {
                        sess.stop();
                        if let Some(api) = active_api.take() {
                            finish_active_api(api, sess);
                        }
                        let mut s = shared.borrow_mut();
                        s.phase = SessionPhase::Idle;
                        s.llm_waiting_busy_cores = false;
                        s.notify();
                    }
                }
                UiAction::ToggleThinking => {
                    let mut s = shared.borrow_mut();
                    s.thinking = !s.thinking;
                    s.notify();
                }
                UiAction::ToggleTools => {
                    let mut s = shared.borrow_mut();
                    if s.sys.has_tools {
                        s.tools_enabled = !s.tools_enabled;
                        s.notify();
                    }
                }
                UiAction::CycleLoopCd => {
                    if let Some(sess) = session.as_mut()
                        && sess.is_looped()
                    {
                        let mode = sess.cycle_loopcd_mode();
                        kprintln!("[llm] LoopCD mode -> {}", mode.label());
                        let mut s = shared.borrow_mut();
                        s.loopcd_label = mode.label();
                        s.notify();
                    }
                }
                UiAction::CyclePowerProfile => {
                    let prof = power::cycle_profile();
                    power::tick(session.as_ref().is_some_and(LlmSession::is_busy));
                    kprintln!("[power] Profile -> {}", prof.label());
                    let mut s = shared.borrow_mut();
                    set_str_in_place(&mut s.power_label, prof.label());
                    s.thermal_pill = power::format_header_pill();
                    s.notify();
                }
                UiAction::ToggleRing0 => {
                    let unlocked = ring0::toggle_write_unlock();
                    let mut s = shared.borrow_mut();
                    s.ring0_unlocked = unlocked;
                    s.notify();
                }
                UiAction::RunBenchmark => {
                    if !session.as_ref().is_some_and(LlmSession::is_busy) {
                        start_prompt(
                            &shared,
                            &mut session,
                            String::from(
                                "What is 2 + 2, and why is bare-metal OS programming in Rust fast?",
                            ),
                            false,
                            true,
                            48,
                        );
                    }
                }
                UiAction::ClearChat => {
                    if let Some(sess) = session.as_mut() {
                        sess.clear_context();
                    }
                    let mut s = shared.borrow_mut();
                    s.messages.clear();
                    s.phase = SessionPhase::Idle;
                    s.perf.kv_pos = 0;
                    s.scroll_to_top();
                    s.pin_to_bottom = true;
                    s.notify();
                }
                UiAction::OpenModelChooser => {
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.open_or_focus(desktop::AppId::Models);
                        s.load_error = None;
                        s.scroll_app_to_top(desktop::AppId::Models);
                        s.notify();
                    }
                    let _ = raise_builtin_window(&mut ui, desktop::AppId::Models);
                }
                UiAction::CloseModelChooser => {
                    let mut s = shared.borrow_mut();
                    if s.sys.has_model {
                        s.desktop.close(desktop::AppId::Models);
                        s.load_error = None;
                        s.notify();
                    }
                }
                UiAction::RescanModels => {
                    active_model_load.start_rescan();
                }
                #[cfg(feature = "desktop-demo")]
                UiAction::OpenDemo { tab, gpu } => {
                    if gpu && !gpu_user_unloaded && nvgpu::has_supported_gpu() && !nvgpu::is_ready()
                    {
                        init_gpu_and_update_ui(&shared, &mut ui, &mut hw_fb, cursor_moved, false);
                    }
                    let gpu_free = nvgpu_exec::is_compute_ready()
                        && vram_arbiter::mode() == vram_arbiter::VramPoolMode::DesktopOnly;
                    let want_gpu = gpu && gpu_free;
                    let opened = open_demo_session(
                        boot_info.fb.width,
                        boot_info.fb.height,
                        ui_scale,
                        tab.as_deref(),
                        want_gpu,
                        &mut hw_fb,
                        cursor_x,
                        cursor_y,
                        cursor_moved,
                    )
                    .or_else(|err| {
                        kprintln!("[demo] GPU open failed ({}); falling back to CPU", err);
                        open_demo_session(
                            boot_info.fb.width,
                            boot_info.fb.height,
                            ui_scale,
                            tab.as_deref(),
                            false,
                            &mut hw_fb,
                            cursor_x,
                            cursor_y,
                            cursor_moved,
                        )
                    });
                    match opened {
                        Ok(sess) => {
                            let msg = if sess.is_gpu() {
                                String::from("Cranpose Demo on RTX GPU (Esc to exit)")
                            } else if gpu && nvgpu_exec::is_compute_ready() {
                                String::from(
                                    "Cranpose Demo on CPU (unload LLM for RTX GPU, Esc exits)",
                                )
                            } else {
                                String::from("Cranpose Demo on CPU (Esc to exit)")
                            };
                            kprintln!("[demo] {}", msg);
                            demo_ui = Some(sess);
                            shared
                                .borrow_mut()
                                .desktop
                                .show_toast(msg, cpu::now_nanos());
                        }
                        Err(err) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(
                                join2("The demo did not start: ", &err),
                                cpu::now_nanos(),
                            );
                            s.notify();
                        }
                    }
                }
                UiAction::LoadModel(idx) => {
                    gpu_user_unloaded = false;
                    if let Some(sess) = session.as_mut()
                        && sess.is_busy()
                    {
                        sess.stop();
                        if let Some(api) = active_api.take() {
                            finish_active_api(api, sess);
                        }
                    }
                    let load_ctx = nvgpu_qwen4::effective_max_seq_len(max_seq_len);
                    active_model_load.start_ui(
                        idx,
                        load_ctx,
                        cranos_runtime::boot_profile::BootProfile::new(),
                        &shared,
                        &mut session,
                    );
                }
                UiAction::UnloadModel => {
                    unload_active_model_async(
                        "UI",
                        &mut gsp_autostart,
                        &mut active_model_load,
                        &mut session,
                        &mut active_api,
                        &shared,
                    );
                    let _ = raise_builtin_window(&mut ui, desktop::AppId::Models);
                }
                UiAction::ToggleTriage => {
                    let opening = !shared.borrow().desktop.is_visible(desktop::AppId::Triage);
                    if opening {
                        let on_triage = shared.borrow().system_tab == system_ui::SystemTab::Triage;
                        disk_look::start();
                        if on_triage {
                            triage_look::start_if_idle();
                        }
                        {
                            let mut s = shared.borrow_mut();
                            s.desktop.open_or_focus(desktop::AppId::Triage);
                            s.scroll_app_to_top(desktop::AppId::Triage);
                            s.notify();
                        }
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Triage);
                    } else {
                        let mut s = shared.borrow_mut();
                        s.desktop.close(desktop::AppId::Triage);
                        s.notify();
                    }
                }
                UiAction::RefreshTriage => {
                    triage_look::start();
                    shared.borrow_mut().notify();
                }
                UiAction::CheckMemory => {
                    memory_check::again();
                    shared.borrow_mut().notify();
                }
                UiAction::RefreshStorage => disk_look::start(),
                UiAction::RefreshDisplays => {
                    let _ = gpu_bridge::request_display_refresh();
                    let outputs = gpu_bridge::display_outputs_snapshot().map(Rc::new);
                    let vdisps = Rc::new(vr_host::virtual_displays_summary());
                    let mut s = shared.borrow_mut();
                    s.display_outputs = outputs;
                    s.virtual_displays = vdisps;
                    s.notify();
                }
                UiAction::ApplyDisplayMode {
                    name,
                    enabled,
                    width,
                    height,
                    millihz,
                    layout,
                } => {
                    let pref = cranos_runtime::system_config::DisplayOutputPref {
                        name: name.clone(),
                        enabled,
                        width,
                        height,
                        millihz,
                        layout,
                    };
                    let save_err = system_config::apply_change(
                        system_config::ConfigChange::SetDisplayMode(pref),
                    )
                    .err();
                    let msg = match gpu_bridge::request_display_mode(
                        &name, enabled, width, height, millihz, layout,
                    ) {
                        Ok(()) => format_apply_display_toast(
                            &name,
                            enabled,
                            width,
                            height,
                            millihz,
                            layout.label(),
                            save_err.as_deref(),
                        ),
                        Err(e) => e,
                    };
                    let mut s = shared.borrow_mut();
                    s.desktop.show_toast(msg, cpu::now_nanos());
                    s.notify();
                }
                UiAction::OpenAppInstaller => {
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.launcher = None;
                        s.desktop.open_or_focus(desktop::AppId::Triage);
                        s.system_tab = system_ui::SystemTab::Installer;
                        s.desktop.active_input = desktop::InputTarget::InstallerQuery;
                        s.notify();
                    }
                    let _ = raise_builtin_window(&mut ui, desktop::AppId::Triage);
                }
                UiAction::InstallerSearch => {
                    let q = shared.borrow().installer_query.clone();
                    net_tasks.start_installer_search(&shared, &q);
                }
                UiAction::InstallerSelect(name, src) => {
                    app_installer::select_package(&name, src);
                    shared.borrow_mut().notify();
                }
                UiAction::InstallerToggleOption(opt) => {
                    app_installer::toggle_option(opt);
                    shared.borrow_mut().notify();
                }
                UiAction::InstallerSetTargetContainer(target) => {
                    app_installer::set_target_container(target);
                    shared.borrow_mut().notify();
                }
                UiAction::InstallerInstall { confirmed } => {
                    let msg = app_installer::install_selected(confirmed);
                    let mut s = shared.borrow_mut();
                    if let Some(msg) = msg {
                        s.desktop.show_toast(
                            cranos_runtime::user_message::install_notice(&msg),
                            cpu::now_nanos(),
                        );
                    }
                    s.notify();
                }
                UiAction::InstallerCancel(job_id) => {
                    let msg = match app_installer::cancel_install(job_id) {
                        Ok(m) | Err(m) => m,
                    };
                    let mut s = shared.borrow_mut();
                    s.desktop.show_toast(msg, cpu::now_nanos());
                    s.notify();
                }
                UiAction::InstallerRescan => {
                    app_installer::rescan_builder();
                    shared.borrow_mut().notify();
                }
                UiAction::RefreshVrMenu => {
                    let menu = Rc::new(vr_host::local_menu_snapshot());
                    let mut s = shared.borrow_mut();
                    s.vr_menu = menu;
                    s.notify();
                }
                UiAction::VrMenuRequest(req) => {
                    let note = vr_host::apply_local_menu_request(req);
                    let menu = Rc::new(vr_host::local_menu_snapshot());
                    let vdisps = Rc::new(vr_host::virtual_displays_summary());
                    let mut s = shared.borrow_mut();
                    s.vr_menu = menu;
                    s.virtual_displays = vdisps;
                    if let Some(msg) = note {
                        s.desktop.show_toast(msg, cpu::now_nanos());
                    }
                    s.notify();
                }
                UiAction::NetworkDhcpRefresh => {
                    let msg = match net::run_dhcp_refresh() {
                        Ok(ok) => ok,
                        Err(err) => {
                            kprintln!("[net] DHCP refresh failed: {err}");
                            cranos_runtime::user_message::network_refresh_failure(err)
                        }
                    };
                    let mut s = shared.borrow_mut();
                    s.wifi.notice =
                        cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone());
                    s.desktop.show_toast(msg, cpu::now_nanos());
                    s.notify();
                }
                UiAction::WifiScan => {
                    let notice = match wifi::request_scan() {
                        Ok(()) => cranos_runtime::wifi::notice::WifiUiNotice::Scanning,
                        Err(err) => cranos_runtime::wifi::notice::WifiUiNotice::Message(join2(
                            "Wi-Fi scan failed: ",
                            &err,
                        )),
                    };
                    let mut s = shared.borrow_mut();
                    s.wifi.notice = notice;
                    s.notify();
                }
                UiAction::WifiConnect => {
                    let (ssid, mut pass, open, save, auto_connect) = {
                        let mut s = shared.borrow_mut();
                        let pass = s.wifi.take_passphrase();
                        if matches!(
                            s.desktop.active_input,
                            desktop::InputTarget::WifiSsid | desktop::InputTarget::WifiPassphrase
                        ) {
                            s.desktop.active_input = desktop::InputTarget::None;
                        }
                        (
                            // Preserve exact IEEE 802.11 SSID (spaces may be significant).
                            s.wifi.ssid_input.clone(),
                            pass,
                            s.wifi.open_network,
                            s.wifi.save_profile,
                            s.wifi.auto_connect,
                        )
                    };
                    let res = if open {
                        wifi::connect_open(&ssid, save, auto_connect)
                    } else {
                        wifi::connect_wpa2(&ssid, &pass, save, auto_connect)
                    };
                    unsafe {
                        for b in pass.as_bytes_mut() {
                            core::ptr::write_volatile(b, 0);
                        }
                    }
                    drop(pass);
                    let (notice, toast) = match res {
                        Ok(()) => {
                            let toast = join3("Connecting to '", &ssid, "'...");
                            (
                                cranos_runtime::wifi::notice::WifiUiNotice::Connecting {
                                    target_ssid: ssid,
                                },
                                toast,
                            )
                        }
                        Err(err) => {
                            let msg = join2("Wi-Fi connect failed: ", &err);
                            (
                                cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone()),
                                msg,
                            )
                        }
                    };
                    let mut s = shared.borrow_mut();
                    s.wifi.notice = notice;
                    let live = wifi::status_info();
                    let _ = s.wifi.notice.reconcile(live.as_live_status());
                    s.desktop.show_toast(toast, cpu::now_nanos());
                    s.notify();
                }
                UiAction::WifiConnectSaved(ssid) => {
                    let (notice, toast) = match wifi::connect_saved(&ssid) {
                        Ok(()) => {
                            let toast = join3("Connecting to saved profile '", &ssid, "'...");
                            (
                                cranos_runtime::wifi::notice::WifiUiNotice::Connecting {
                                    target_ssid: ssid,
                                },
                                toast,
                            )
                        }
                        Err(err) => {
                            let msg = join2("Wi-Fi connect failed: ", &err);
                            (
                                cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone()),
                                msg,
                            )
                        }
                    };
                    let mut s = shared.borrow_mut();
                    s.wifi.clear_passphrase();
                    s.wifi.notice = notice;
                    let live = wifi::status_info();
                    let _ = s.wifi.notice.reconcile(live.as_live_status());
                    s.desktop.show_toast(toast, cpu::now_nanos());
                    s.notify();
                }
                UiAction::WifiDisconnect => {
                    let msg = match wifi::disconnect() {
                        Ok(()) => String::from("Wi-Fi disconnected"),
                        Err(err) => join2("Wi-Fi disconnect failed: ", &err),
                    };
                    let mut s = shared.borrow_mut();
                    s.wifi.clear_passphrase();
                    s.wifi.notice =
                        cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone());
                    s.desktop.show_toast(msg, cpu::now_nanos());
                    s.notify();
                }
                UiAction::WifiForget(ssid) => {
                    let msg = match wifi::forget_profile(&ssid) {
                        Ok(true) => join3("Removed saved Wi-Fi profile '", &ssid, "'"),
                        Ok(false) => join3("Saved profile '", &ssid, "' not found"),
                        Err(err) => join2("Forget failed: ", &err),
                    };
                    let mut s = shared.borrow_mut();
                    s.wifi.notice =
                        cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone());
                    s.desktop.show_toast(msg, cpu::now_nanos());
                    s.notify();
                }
                UiAction::UpdateConfig(change) => {
                    shared.borrow_mut().desktop.dock_pull = None;
                    match system_config::apply_change(change) {
                        Ok(_) => {
                            app_registry::refresh();
                            // The control shows the new value. Only a failure needs a message.
                            shared.borrow_mut().notify();
                        }
                        Err(err) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(
                                join2("The setting was not saved: ", &err),
                                cpu::now_nanos(),
                            );
                            s.notify();
                        }
                    }
                }
                UiAction::StartStorageService => match tools::start_storage_service_vm() {
                    Ok(()) => {
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(
                            String::from("The storage service starts"),
                            cpu::now_nanos(),
                        );
                        s.notify();
                    }
                    Err(err) => {
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(
                            join2("The storage service did not start: ", &err),
                            cpu::now_nanos(),
                        );
                        s.notify();
                    }
                },
                UiAction::StopStorageService => {
                    let mut s = shared.borrow_mut();
                    if let Some(result) = storage_bridge::start_ui_eject() {
                        s.desktop
                            .show_toast(storage_bridge::eject_toast(result), cpu::now_nanos());
                    }
                    s.notify();
                }
                UiAction::OpenContainerEditor(idx_opt) => {
                    disk_look::start();
                    let draft = idx_opt.and_then(|idx| {
                        live_window::catalog()
                            .get(idx)
                            .map(|e| ui::ContainerEditorDraft::from_entry(idx, e))
                    });
                    let mut s = shared.borrow_mut();
                    s.system_tab = system_ui::SystemTab::Storage;
                    s.container_editor = draft;
                    s.desktop.open_or_focus(desktop::AppId::Triage);
                    s.notify();
                    drop(s);
                    let _ = raise_builtin_window(&mut ui, desktop::AppId::Triage);
                }
                UiAction::StartAddContainer {
                    image,
                    program,
                    has_venus,
                    has_audio,
                    has_vfs_ro,
                } => {
                    let mut s = shared.borrow_mut();
                    s.container_editor = Some(ui::ContainerEditorDraft::new_discovered(
                        image, program, has_venus, has_audio, has_vfs_ro,
                    ));
                    s.desktop.active_input = desktop::InputTarget::ContainerLabel;
                    s.notify();
                }
                UiAction::SaveContainerDraft => {
                    let prepared = {
                        let s = shared.borrow();
                        s.container_editor
                            .as_ref()
                            .map(|draft| (draft.index, draft.into_entry().map_err(String::from)))
                    };
                    if let Some((index, res)) = prepared {
                        let res = res
                            .and_then(|entry| system_config::upsert_container_entry(index, entry));
                        match res {
                            Ok(()) => {
                                disk_look::start();
                                let mut s = shared.borrow_mut();
                                let saved = s.container_editor.take();
                                if s.desktop.active_input == desktop::InputTarget::ContainerLabel {
                                    s.desktop.active_input = desktop::InputTarget::None;
                                }
                                let label = saved.as_ref().map_or("", |d| d.label.as_str());
                                s.desktop.show_toast(
                                    join2("Saved the container ", label),
                                    cpu::now_nanos(),
                                );
                                s.notify();
                            }
                            Err(err) => {
                                let mut s = shared.borrow_mut();
                                s.desktop.show_toast(
                                    join2("The container was not saved: ", &err),
                                    cpu::now_nanos(),
                                );
                                s.notify();
                            }
                        }
                    }
                }
                UiAction::RemoveContainer(idx) => {
                    match system_config::remove_container_entry(idx) {
                        Ok(()) => {
                            disk_look::start();
                            let mut s = shared.borrow_mut();
                            s.container_editor = None;
                            if s.desktop.active_input == desktop::InputTarget::ContainerLabel {
                                s.desktop.active_input = desktop::InputTarget::None;
                            }
                            s.desktop.show_toast(
                                String::from("Removed the container"),
                                cpu::now_nanos(),
                            );
                            s.notify();
                        }
                        Err(err) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(
                                join2("The container was not removed: ", &err),
                                cpu::now_nanos(),
                            );
                            s.notify();
                        }
                    }
                }
                UiAction::CancelContainerEditor => {
                    let mut s = shared.borrow_mut();
                    s.container_editor = None;
                    if s.desktop.active_input == desktop::InputTarget::ContainerLabel {
                        s.desktop.active_input = desktop::InputTarget::None;
                    }
                    s.notify();
                }
                UiAction::DiagnoseTriageWithLlm => {
                    if !session.as_ref().is_some_and(LlmSession::is_busy) && session.is_some() {
                        let report = {
                            let mut s = shared.borrow_mut();
                            s.desktop.open_or_focus(desktop::AppId::Chat);
                            s.notify();
                            if s.triage_report.is_empty() {
                                None
                            } else {
                                Some(s.triage_report.clone())
                            }
                        };
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Chat);
                        if let Some(report) = report {
                            start_triage_llm_diagnosis(&shared, &mut session, &report);
                        } else {
                            triage_look::start_for_llm();
                        }
                    }
                }
                UiAction::OpenApplication(handle) => {
                    let opened = match applications::open(handle) {
                        Ok(()) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.close_popovers();
                            s.notify();
                            true
                        }
                        Err(message) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.close_popovers();
                            s.desktop.show_toast(message, cpu::now_nanos());
                            s.notify();
                            false
                        }
                    };
                    if opened && let Some(state) = applications::window_state(handle) {
                        let _ = ui.raise_window_by_state(state);
                    }
                }
                UiAction::FocusV2Window(host_id) => {
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.close_popovers();
                        s.notify();
                    }
                    if let Some(eff) = live_window::activate_v2_dock_task(host_id) {
                        if eff != host_id
                            && let Some(owner_state) = live_window::v2_window_state(host_id)
                        {
                            let _ = ui.raise_window_by_state(owner_state);
                        }
                        if let Some((_, state)) = live_window::take_v2_pending_raise() {
                            let _ = ui.raise_window_by_state(state);
                        } else if let Some(state) = live_window::v2_window_state(eff) {
                            let _ = ui.raise_window_by_state(state);
                        }
                    }
                }
                UiAction::WinOpen(id) => {
                    refresh_app_open_state(&shared, id);
                    open_builtin_window(&mut ui, &shared, id);
                }
                UiAction::OpenSetting(tag) => system_ui::open_choice_of(&shared, tag),
                UiAction::ShowContainers { dock } => {
                    let id = desktop::AppId::Guest;
                    let top = ui
                        .top_normal_window()
                        .is_some_and(|(title, state)| is_builtin_window(id, title, state));
                    if live_window::shows_guest()
                        || !(dock && top && shared.borrow().desktop.is_focused(id))
                    {
                        open_containers(&mut ui, &shared);
                    } else {
                        shared.borrow_mut().actions.push(UiAction::WinMinimize(id));
                    }
                }
                UiAction::WinDockClick(id) => {
                    refresh_app_open_state(&shared, id);
                    let top_builtin = ui
                        .top_normal_window()
                        .is_some_and(|(title, state)| is_builtin_window(id, title, state));
                    if shared.borrow().desktop.is_focused(id) && top_builtin {
                        let mut s = shared.borrow_mut();
                        s.desktop.minimize(id);
                        s.desktop.close_popovers();
                        s.notify();
                    } else {
                        open_builtin_window(&mut ui, &shared, id);
                    }
                }
                UiAction::StartGuest(entry, temporary) => {
                    if entry.is_some_and(|app| live_window::open_after_close(app, temporary, None))
                    {
                        continue;
                    }
                    if let cranos_runtime::app_model::FocusRunningSession::MatchingMode { saved } =
                        cranos_runtime::app_model::focus_rule_for_launch(
                            cranos_runtime::app_model::LaunchTrigger::ExplicitGuestStart,
                            temporary,
                        )
                        && let Some(idx) = entry
                        && focus_running_program(&mut ui, &shared, idx, saved)
                    {
                        continue;
                    }
                    if let Some(text) =
                        tools::start_error(entry, &tools::start_guest(entry, temporary))
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(text, cpu::now_nanos());
                        s.notify();
                    } else {
                        let mut s = shared.borrow_mut();
                        s.desktop.launcher = None;
                        s.desktop.open_or_focus(desktop::AppId::Guest);
                        s.notify();
                    }
                }
                UiAction::OpenOrResumeContainer(idx) => {
                    let catalog = live_window::catalog();
                    let temporary = catalog
                        .get(idx)
                        .is_some_and(system_config::default_temporary);
                    if live_window::open_after_close(idx, temporary, None) {
                        continue;
                    }
                    if let cranos_runtime::app_model::FocusRunningSession::MatchingMode { saved } =
                        cranos_runtime::app_model::focus_rule_for_launch(
                            cranos_runtime::app_model::LaunchTrigger::ContainerIcon,
                            temporary,
                        )
                        && focus_running_program(&mut ui, &shared, idx, saved)
                    {
                        continue;
                    }
                    let answer = tools::start_guest(Some(idx), temporary);
                    if let Some(text) = tools::start_error(Some(idx), &answer) {
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(text, cpu::now_nanos());
                        s.notify();
                    } else {
                        open_builtin_window(&mut ui, &shared, desktop::AppId::Guest);
                    }
                }
                UiAction::SelectGuest(from, to) => {
                    if live_window::select(from, to) {
                        shared.borrow_mut().notify();
                    }
                }
                action @ (UiAction::CloseGuest(surface) | UiAction::QuitGuest(surface)) => {
                    let quits = matches!(action, UiAction::QuitGuest(_));
                    #[cfg(feature = "wgpu-custom")]
                    crate::wgpu_custom::revoke_surface_shaders(surface);
                    live_window::close_and_show_next(
                        surface,
                        if quits {
                            live_window::quit
                        } else {
                            live_window::close
                        },
                    );
                    shared.borrow_mut().notify();
                }
                UiAction::ShowGuest {
                    binding,
                    launch,
                    dock,
                } => {
                    let hides = live_window::common_guests().iter().any(|guest| {
                        guest.binding == binding
                            && guest.launch == launch
                            && guest.shown
                            && guest.hides
                    });
                    let next = if dock && hides {
                        live_window::use_guest(binding);
                        UiAction::WinDockClick(desktop::AppId::Guest)
                    } else if live_window::show_program(binding, launch.as_slice()) {
                        UiAction::WinOpen(desktop::AppId::Guest)
                    } else {
                        continue;
                    };
                    let mut s = shared.borrow_mut();
                    s.actions.push(next);
                    s.notify();
                }
                UiAction::EndKeptCard(program) => kept_cards::close(&program),
                UiAction::QuitProgram(window) => live_window::quit_programs(&[window]),
                UiAction::CloseV2Window(window) => live_window::close_v2_window(window),
                UiAction::RelaunchGuest(surface, app) => session_end::relaunch(surface, app),
                UiAction::WinClose(id) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.close(id);
                    s.notify();
                }
                UiAction::WinMinimize(id) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.minimize(id);
                    s.notify();
                }
                UiAction::WinMaximize(id) => {
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.toggle_maximize(id);
                        s.notify();
                    }
                    let _ = raise_builtin_window(&mut ui, id);
                }
                UiAction::MinimizeV2Window(host_id) => {
                    live_window::minimize_v2_windows(Some(host_id));
                    shared.borrow_mut().notify();
                }
                UiAction::ZoomV2Window(host_id) => {
                    let mut s = shared.borrow_mut();
                    live_window::toggle_v2_window_maximize(
                        host_id,
                        s.desktop.workspace_w(),
                        s.desktop.workspace_h(),
                    );
                    s.notify();
                }
                UiAction::WinMinimizeAll => {
                    live_window::minimize_v2_windows(None);
                    let mut s = shared.borrow_mut();
                    s.desktop.minimize_all();
                    s.notify();
                }
                UiAction::SwitchWorkspace(ws) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.switch_workspace(ws);
                    s.notify();
                }
                UiAction::ToggleLayout => {
                    let mut s = shared.borrow_mut();
                    s.desktop.toggle_layout();
                    s.notify();
                }
                UiAction::KiwixHistoryBack => {
                    let prev = shared.borrow_mut().kiwix.history.pop();
                    if let Some((arch, path, _)) = prev {
                        tools_look::kiwix_open(&shared, arch, path, 0, true);
                    }
                }
                UiAction::KiwixRescan => {
                    defer_zims = false;
                    tools_look::kiwix_discover(&shared, true);
                }
                UiAction::KiwixSearch => {
                    let (q, arch, mode) = {
                        let s = shared.borrow();
                        (
                            s.kiwix.query.clone(),
                            s.kiwix.selected_archive.clone(),
                            s.kiwix.mode.clone(),
                        )
                    };
                    if !q.trim().is_empty() {
                        tools_look::kiwix_search(&shared, q, arch, mode);
                    }
                }
                UiAction::KiwixOpen {
                    archive,
                    path,
                    offset,
                } => {
                    tools_look::kiwix_open(&shared, archive, path, offset, false);
                }
                UiAction::FilesNavigate(path) => files_ui::navigate(&shared, path),
                UiAction::FilesToggleHidden => {
                    let mut s = shared.borrow_mut();
                    s.files.show_hidden = !s.files.show_hidden;
                    s.scroll_app_to_top(desktop::AppId::Files);
                    s.notify();
                }
                UiAction::FilesStep(step) => {
                    files_ui::step(&ui::UiHandle(Rc::clone(&shared)), step)
                }
                UiAction::FilesSelect(path) => files_ui::select(&path, &shared),
                UiAction::FilesOpen(path) => {
                    if let Err(e) = intents::dispatch_open(&path, None, None, &shared) {
                        let mut s = shared.borrow_mut();
                        write_join2_into(&mut s.files.status, "Open error: ", &e);
                        s.desktop
                            .show_toast(join2("The file did not open: ", &e), cpu::now_nanos());
                        s.notify();
                    }
                }
                UiAction::StopFileChanges { guest, grant } => {
                    vfs_ro::stop_changes(guest, grant);
                    shared.borrow_mut().notify();
                }
                UiAction::OpenLink { question, allow } => links::open(&shared, &question, allow),
                UiAction::OldMemory { question, answer } => {
                    old_memory::answer(&shared, question, answer)
                }
                UiAction::FilesOpenWith { path, target } => {
                    if let Err(e) = intents::dispatch_open(&path, None, Some(target), &shared) {
                        let mut s = shared.borrow_mut();
                        write_join2_into(&mut s.files.status, "Open With error: ", &e);
                        s.desktop
                            .show_toast(join2("The file did not open: ", &e), cpu::now_nanos());
                        s.notify();
                    }
                }
                UiAction::FilesSetDefault {
                    media,
                    verb,
                    target,
                } => match system_config::apply_change(system_config::ConfigChange::SetIntent {
                    media,
                    verb,
                    target,
                }) {
                    Ok(_) => {
                        let mut s = shared.borrow_mut();
                        if !s.files.selected_path.is_empty() {
                            let res = intents::resolve_for_path(&s.files.selected_path, Some(verb));
                            s.files.intent_resolution = Some(res);
                        }
                        write_saved_default_status_into(
                            &mut s.files.status,
                            media.mime(),
                            verb.as_str(),
                        );
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        write_join2_into(&mut s.files.status, "Save default failed: ", &e);
                        s.notify();
                    }
                },
                UiAction::FilesClearDefault { media, verb } => {
                    match system_config::apply_change(system_config::ConfigChange::ClearIntent {
                        media,
                        verb,
                    }) {
                        Ok(_) => {
                            let mut s = shared.borrow_mut();
                            if !s.files.selected_path.is_empty() {
                                let res =
                                    intents::resolve_for_path(&s.files.selected_path, Some(verb));
                                s.files.intent_resolution = Some(res);
                            }
                            write_join2_into(
                                &mut s.files.status,
                                "Reset default for ",
                                media.mime(),
                            );
                            s.notify();
                        }
                        Err(e) => {
                            let mut s = shared.borrow_mut();
                            write_join2_into(&mut s.files.status, "Reset default failed: ", &e);
                            s.notify();
                        }
                    }
                }
                UiAction::FilesBuildIndex(path) => {
                    tools_look::start_search_index(&shared, path);
                }
                UiAction::FilesQuery => {
                    let (q, m) = {
                        let s = shared.borrow();
                        (s.files.search_query.clone(), s.files.search_mode.clone())
                    };
                    if q.trim().is_empty() {
                        let mut s = shared.borrow_mut();
                        s.files.search = None;
                        s.notify();
                    } else if tools_look::is_search_indexing() {
                        tools_look::queue_search_query();
                        let mut s = shared.borrow_mut();
                        s.files.reading = true;
                        s.notify();
                    } else if search_index::stats().is_none() {
                        let mut s = shared.borrow_mut();
                        s.files.search = Some(files_ui::FilesSearch::NoIndex);
                        s.files.reading = false;
                        s.notify();
                    } else {
                        match search_index::query(&q, &m, 20) {
                            Ok((hits, us)) => {
                                let mut s = shared.borrow_mut();
                                write_u64_wrapped_into(
                                    &mut s.files.status,
                                    "Searched in ",
                                    us,
                                    " us",
                                );
                                s.files.search = Some(files_ui::FilesSearch::Hits(hits.into()));
                                s.files.reading = false;
                                s.notify();
                            }
                            Err(e) => {
                                let mut s = shared.borrow_mut();
                                write_join2_into(&mut s.files.status, "Search error: ", &e);
                                s.notify();
                            }
                        }
                    }
                }
                UiAction::EditorNew => {
                    let mut s = shared.borrow_mut();
                    let is_asm = s.editor.is_asm;
                    s.open_in_editor(
                        if is_asm {
                            "untitled.asm"
                        } else {
                            "untitled.cs"
                        },
                        if is_asm {
                            "mov rax, 42\nret"
                        } else {
                            "return 42;"
                        },
                        is_asm,
                    );
                    work_state::editor_open_unsaved();
                    s.editor.ram_files = cranscript::ram_list();
                    s.desktop.open_or_focus(desktop::AppId::Editor);
                    s.notify();
                    drop(s);
                    let _ = raise_builtin_window(&mut ui, desktop::AppId::Editor);
                }
                UiAction::EditorOpen(path) => {
                    if let Some(src) = cranscript::ram_read(&path) {
                        let is_asm = path.ends_with(".asm") || path.ends_with(".s");
                        {
                            let mut s = shared.borrow_mut();
                            s.open_in_editor(&path, &src, is_asm);
                            s.editor.dirty = false;
                            // `/ram` files are volatile RAM-only copies lost on restart.
                            work_state::editor_open_ram();
                            s.editor.ram_files = cranscript::ram_list();
                            s.desktop.open_or_focus(desktop::AppId::Editor);
                            s.notify();
                        }
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Editor);
                    }
                }
                UiAction::EditorSave => {
                    let (raw_name, src) = {
                        let s = shared.borrow();
                        (s.editor.filename.clone(), s.editor.source.clone())
                    };
                    let save_token = work_state::editor_begin_save();
                    let target = format_ram_target(raw_name.trim().trim_start_matches("/ram/"));
                    match cranscript::ram_hot_reload(&target, &src) {
                        Ok(n) => {
                            work_state::editor_finish_save(
                                save_token,
                                cranos_runtime::work_state::SaveOutcome::Volatile,
                            );
                            let mut s = shared.borrow_mut();
                            s.editor.dirty = false;
                            s.editor.ram_files = cranscript::ram_list();
                            s.editor.output_ok = true;
                            s.editor.last_error.clear();
                            if s.editor.status.capacity() < 24 {
                                s.editor.status.reserve(24);
                            }
                            s.editor.status.clear();
                            s.editor.status.push_str("Saved, ");
                            cranos_shell::files::bytes_text_into(n as u64, &mut s.editor.status);
                            s.desktop
                                .show_toast(format_saved_ram_toast(&target), cpu::now_nanos());
                            s.notify();
                        }
                        Err(e) => {
                            work_state::editor_finish_save(
                                save_token,
                                cranos_runtime::work_state::SaveOutcome::Failed,
                            );
                            let mut s = shared.borrow_mut();
                            write_join2_into(
                                &mut s.editor.output,
                                "The text has an error, so the saved file did not change:\n",
                                &e,
                            );
                            s.editor.last_error = e;
                            set_str_in_place(&mut s.editor.status, "Not saved");
                            s.editor.output_ok = false;
                            s.notify();
                        }
                    }
                }
                UiAction::EditorRun => {
                    let (src, is_asm) = {
                        let s = shared.borrow();
                        (s.editor.source.clone(), s.editor.is_asm)
                    };
                    if is_asm {
                        let joined = sandbox::clean_asm_source(&src);
                        match sandbox::exec_x86_ring3(&joined, 0, 0, 0, 0, 250) {
                            Ok(ok) => {
                                let mut s = shared.borrow_mut();
                                write_asm_output_into(
                                    &mut s.editor.output,
                                    ok.rax,
                                    ok.scratch_nonzero_qwords.first().copied(),
                                    ok.code_bytes,
                                    ok.elapsed_ns,
                                );
                                s.editor.output_ok = true;
                                s.editor.last_error.clear();
                                write_u64_wrapped_into(
                                    &mut s.editor.status,
                                    "Finished in ",
                                    ok.elapsed_ns,
                                    " ns",
                                );
                                s.notify();
                            }
                            Err(e) => {
                                let mut s = shared.borrow_mut();
                                let ed = &mut s.editor;
                                let view = match &e {
                                    sandbox::SandboxError::NotReady(msg) => {
                                        SandboxErrorView::NotReady(msg)
                                    }
                                    sandbox::SandboxError::Assemble(msg) => {
                                        SandboxErrorView::Assemble(msg)
                                    }
                                    sandbox::SandboxError::Fault(f) => {
                                        SandboxErrorView::Fault(SandboxFaultView {
                                            fault: FaultInfoView {
                                                vector: f.fault.vector,
                                                error_code: f.fault.error_code,
                                                rip: f.fault.rip,
                                                cr2: f.fault.cr2,
                                                rsp: f.fault.rsp,
                                                rax: f.fault.rax,
                                                rbx: f.fault.rbx,
                                                rcx: f.fault.rcx,
                                                rdx: f.fault.rdx,
                                                rsi: f.fault.rsi,
                                                rdi: f.fault.rdi,
                                            },
                                            elapsed_ns: f.elapsed_ns,
                                            code_bytes: f.code_bytes,
                                            code_offset: f.code_offset,
                                            faulting_bytes_hex: &f.faulting_bytes_hex,
                                            pf_reason: &f.pf_reason,
                                            patch_hint: &f.patch_hint,
                                        })
                                    }
                                };
                                write_sandbox_error_debug_into(&mut ed.output, view);
                                ed.last_error.clear();
                                ed.last_error.push_str(&ed.output);
                                ed.output_ok = false;
                                set_str_in_place(&mut ed.status, "Stopped with an error");
                                s.notify();
                            }
                        }
                    } else {
                        match cranscript::run_script(&src, None) {
                            Ok(r) => {
                                let mut s = shared.borrow_mut();
                                write_script_output_into(
                                    &mut s.editor.output,
                                    &r.output,
                                    &r.return_val,
                                    r.elapsed_us,
                                );
                                s.editor.output_ok = true;
                                s.editor.last_error.clear();
                                write_u64_wrapped_into(
                                    &mut s.editor.status,
                                    "Finished in ",
                                    r.elapsed_us,
                                    " us",
                                );
                                s.notify();
                                if r.drew_canvas {
                                    need_full_repaint = true;
                                    hold_static_canvas = !r.interactive_canvas;
                                }
                            }
                            Err(e) => {
                                let mut s = shared.borrow_mut();
                                set_str_in_place(&mut s.editor.output, &e.message);
                                s.editor.last_error = e.message;
                                s.editor.output_ok = false;
                                set_str_in_place(&mut s.editor.status, "Stopped with an error");
                                s.notify();
                            }
                        }
                    }
                }
                UiAction::EditorAskAi(fix_mode) => {
                    if session.as_ref().is_some_and(|s| !s.is_busy()) {
                        let (fname, src, is_asm, err, max_tok) = {
                            let s = shared.borrow();
                            (
                                s.editor.filename.clone(),
                                s.editor.source.clone(),
                                s.editor.is_asm,
                                s.editor.last_error.clone(),
                                s.max_gen_tokens,
                            )
                        };
                        let lang = if is_asm { "asm" } else { "cranscript" };
                        let prompt = format_editor_ai_prompt(fix_mode, &fname, lang, &src, &err);
                        shared
                            .borrow_mut()
                            .desktop
                            .open_or_focus(desktop::AppId::Chat);
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Chat);
                        start_prompt(&shared, &mut session, prompt, false, false, max_tok);
                    }
                }
                UiAction::OpenSnippetInEditor { name, code, is_asm } => {
                    {
                        let mut s = shared.borrow_mut();
                        let is_template =
                            desktop::EDITOR_TEMPLATES
                                .iter()
                                .any(|&(tname, tasm, tsrc)| {
                                    tname == name && tasm == is_asm && tsrc == code
                                });
                        s.open_in_editor(&name, &code, is_asm);
                        if is_template {
                            work_state::editor_open_clean();
                        } else {
                            work_state::editor_open_unsaved();
                        }
                        s.editor.ram_files = cranscript::ram_list();
                        s.desktop.open_or_focus(desktop::AppId::Editor);
                        s.desktop.show_toast(
                            join3("Opened ", &name, " in Code Studio"),
                            cpu::now_nanos(),
                        );
                        s.notify();
                    }
                    let _ = raise_builtin_window(&mut ui, desktop::AppId::Editor);
                }
                UiAction::RunCodeSnippet { code, is_asm } => {
                    {
                        let mut s = shared.borrow_mut();
                        s.open_in_editor(
                            if is_asm { "snippet.asm" } else { "snippet.cs" },
                            &code,
                            is_asm,
                        );
                        work_state::editor_open_unsaved();
                        s.editor.ram_files = cranscript::ram_list();
                        s.desktop.open_or_focus(desktop::AppId::Editor);
                        s.actions.push(UiAction::EditorRun);
                        s.notify();
                    }
                    let _ = raise_builtin_window(&mut ui, desktop::AppId::Editor);
                }
                UiAction::WebGo => {
                    let (q, eng) = {
                        let s = shared.borrow();
                        (s.web.query.clone(), s.web.engine.clone())
                    };
                    let qt = q.trim();
                    if qt.starts_with("http://") || qt.starts_with("https://") {
                        shared
                            .borrow_mut()
                            .actions
                            .push(UiAction::WebFetch(String::from(qt)));
                    } else if !qt.is_empty() {
                        net_tasks.start_web_search(&shared, String::from(qt), eng);
                    }
                }
                UiAction::WebFetch(url) => {
                    net_tasks.start_web_fetch(&shared, url);
                }
                UiAction::TerminalOverflow => {
                    {
                        let mut s = shared.borrow_mut();
                        s.terminal.push(
                            3,
                            String::from("error: terminal command exceeds 2048-byte limit"),
                        );
                        s.scroll_app_to_end(desktop::AppId::Terminal);
                        s.notify();
                    }
                    kprintln!("[terminal] error: command exceeds 2048-byte limit");
                }
                UiAction::TerminalExec(cmd) => {
                    let trimmed = cmd.trim();
                    if trimmed.eq_ignore_ascii_case("clear") {
                        let mut s = shared.borrow_mut();
                        s.terminal.lines.clear();
                        s.notify();
                    } else if !trimmed.is_empty() {
                        {
                            let mut s = shared.borrow_mut();
                            s.terminal.push(1, join2("> ", trimmed));
                        }
                        if let Some((kind, out)) =
                            tools::terminal_command(trimmed, &mut terminal_build)
                        {
                            let mut s = shared.borrow_mut();
                            if !out.is_empty() {
                                s.terminal.push(kind, out);
                            }
                            s.scroll_app_to_end(desktop::AppId::Terminal);
                            s.notify();
                        } else if desktop::is_async_terminal_command(trimmed) {
                            tools_look::terminal_exec(String::from(trimmed));
                            let mut s = shared.borrow_mut();
                            s.scroll_app_to_end(desktop::AppId::Terminal);
                            s.notify();
                        } else {
                            let (kind, out, drew, inter) = desktop::exec_terminal(trimmed);
                            if drew {
                                need_full_repaint = true;
                                hold_static_canvas = !inter;
                            }
                            let mut s = shared.borrow_mut();
                            if !out.is_empty() {
                                s.terminal.push(kind, out);
                            }
                            s.scroll_app_to_end(desktop::AppId::Terminal);
                            s.notify();
                        }
                    }
                }
                UiAction::AskAiAbout { title, excerpt } => {
                    if !session.as_ref().is_some_and(LlmSession::is_busy) && session.is_some() {
                        shared
                            .borrow_mut()
                            .desktop
                            .open_or_focus(desktop::AppId::Chat);
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Chat);
                        let prompt = join_parts(&[
                            "Summarize the key points from `",
                            &title,
                            "`:\n\n",
                            &excerpt,
                        ]);
                        let max_tok = shared.borrow().max_gen_tokens;
                        start_prompt(&shared, &mut session, prompt, false, false, max_tok);
                    }
                }
                UiAction::LaunchAppRecord(app_id) => {
                    let now = cpu::now_nanos();
                    match app_registry::launch_app(&app_id, None, &shared) {
                        Ok(msg) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.close_popovers();
                            s.desktop.show_toast(msg, now);
                            s.notify();
                        }
                        Err(err) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(err, now);
                            s.notify();
                        }
                    }
                }
                UiAction::RefreshApps(tell) => {
                    if tell {
                        disk_look::find_programs()
                    } else {
                        disk_look::start()
                    }
                }
                UiAction::CancelWindowsLaunch(run) => {
                    let msg = if win_agent_host::cancel_launch(run) {
                        "Launch cancelled"
                    } else {
                        "Launch is no longer pending"
                    };
                    let mut s = shared.borrow_mut();
                    s.desktop.show_toast(String::from(msg), cpu::now_nanos());
                    s.notify();
                }
                UiAction::DismissWindowsTempDiskWarning(overlay_id) => {
                    if svm_uefi::dismiss_temp_disk_warning(overlay_id) {
                        shared.borrow_mut().notify();
                    }
                }
                UiAction::SetWinRecoveryDesktop(open) => {
                    let now = cpu::now_nanos();
                    let msg = match win_agent_host::set_recovery_desktop(open) {
                        Ok(()) => {
                            if open {
                                String::from("Opened Windows 11 Recovery Desktop")
                            } else {
                                String::from("Returned to Windows 11 App Windows")
                            }
                        }
                        Err(err) => err,
                    };
                    let mut s = shared.borrow_mut();
                    s.desktop.close_popovers();
                    s.desktop.show_toast(msg, now);
                    s.notify();
                }
                UiAction::WarmBaseContainer(image) => {
                    let msg = match tools::warm_base_container(&image) {
                        Ok(m) => m,
                        Err(e) => join2("Warm pool failed: ", &e),
                    };
                    let mut s = shared.borrow_mut();
                    s.desktop.show_toast(msg, cpu::now_nanos());
                    s.notify();
                }
                UiAction::TriggerScreenshot => {
                    app_registry::trigger_screenshot(&shared);
                }
                UiAction::HotkeyStartRecord(id) => {
                    let mut s = shared.borrow_mut();
                    s.hotkey_recording_id = Some(id);
                    s.notify();
                }
                UiAction::HotkeyCancelRecord => {
                    let mut s = shared.borrow_mut();
                    s.hotkey_recording_id = None;
                    s.notify();
                }
                UiAction::HotkeyToggleGuest(id) => {
                    if let Some(mut cur) = system_config::effective_hotkeys()
                        .into_iter()
                        .find(|h| h.id == id)
                    {
                        cur.intercept_in_guest = !cur.intercept_in_guest;
                        let _ = system_config::apply_change(
                            system_config::ConfigChange::SetHotkey(cur),
                        );
                        shared.borrow_mut().notify();
                    }
                }
                UiAction::HotkeyAddApp(app_id) => {
                    let id = sanitize_hk_app_id(&app_id);
                    let binding = cranos_runtime::hotkeys::HotkeyBinding {
                        id: id.clone(),
                        chord: cranos_runtime::hotkeys::HotkeyChord {
                            mods: cranos_runtime::hotkeys::HotkeyModifiers {
                                ctrl: true,
                                alt: true,
                                shift: false,
                                meta: false,
                            },
                            key: String::from("f12"),
                        },
                        action: cranos_runtime::hotkeys::HotkeyAction::LaunchApp(app_id),
                        intercept_in_guest: true,
                    };
                    match system_config::apply_change(system_config::ConfigChange::SetHotkey(
                        binding,
                    )) {
                        Ok(_) => {
                            let mut s = shared.borrow_mut();
                            s.hotkey_recording_id = Some(id);
                            s.notify();
                        }
                        Err(err) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(err, cpu::now_nanos());
                            s.notify();
                        }
                    }
                }
                UiAction::Sleep => {
                    run_sleep_request(&shared, &mut idle, false);
                    input_triggered_render = true;
                }
                UiAction::AskEnd(goal) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.close_popovers();
                    s.desktop.end_dialog = Some(goal);
                    s.notify();
                }
                UiAction::EndSession(goal) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.close_popovers();
                    if let Err(why) = session_end::request(goal, Origin::Person) {
                        s.desktop.show_toast(why.into(), cpu::now_nanos());
                    }
                    s.notify();
                }
                UiAction::CancelEnd(panel) => session_end::cancel(panel),
                UiAction::ShowWaiting(panel) => session_end::show(panel),
                UiAction::EndAnyway(panel) => session_end::anyway(panel),
                UiAction::CloseEnded(panel) => ended_programs::close(panel),
                UiAction::QuitClosed(name) => session_end::delete_memory(&name),
                UiAction::OpenAgain(panel) if ended_programs::shows_programs(panel) => {
                    ended_programs::close(panel);
                    open_containers(&mut ui, &shared);
                }
                UiAction::OpenAgain(panel) => {
                    if let Err(why) = ended_programs::open_again(panel) {
                        zygote_bridge::set_notice(why);
                    }
                }
                // Without a password the page says how to set one.
                UiAction::LockScreen => {
                    if !lock_screen::lock() {
                        shell_ui::open_settings(&shared, system_ui::SystemTab::LockScreen)();
                    }
                }
                UiAction::Password(task) => lock_screen::open(task),
            }
        }

        // 3. Cooperative bare-metal model loading, delayed idle GSP auto-start, and LLM inference
        let mut force_render = input_triggered_render;
        if active_model_load.poll(&shared, &mut session) {
            force_render = true;
        }
        if gsp_autostart.poll(
            deferred.as_ref().is_none_or(startup::Startup::core_ready),
            deferred.is_none(),
            gpu_user_unloaded,
            active_model_load.is_active(),
            boot_autostart.has_pending_gpu_app(),
            &shared,
        ) {
            force_render = true;
        }
        if let Some(sess) = session.as_mut() {
            sess.poll_background();
        }
        nvgpu_qwen4::reconcile_shared_vram_budget();
        if let Some(sess) = session.as_mut()
            && sess.is_busy()
        {
            if active_api.is_none() && input::take_live_cancel() {
                sess.stop();
                let mut s = shared.borrow_mut();
                s.phase = SessionPhase::Idle;
                s.llm_waiting_busy_cores = false;
                s.notify();
                force_render = true;
            } else if let Some(ref api) = active_api
                && !net::is_api_conn_alive(api.conn_idx)
            {
                sess.stop();
                active_api = None;
            }
        } else if !active_model_load.is_active() {
            input::clear_live_cancel();
        }
        if let Some(sess) = session.as_mut()
            && sess.can_step()
        {
            sess.set_active_api_conn(active_api.as_ref().map(|a| a.conn_idx));
            if sess.inference().gpu_attached() && nvgpu_exec::is_compute_ready() {
                nvgpu_exec::set_compute_boost(true);
            }
            vram_arbiter::set_llm_compute_busy(true);
            let mut step = sess.step();
            vram_arbiter::set_llm_compute_busy(false);
            if step.finished || !sess.is_busy() {
                nvgpu_exec::set_compute_boost(false);
            }
            if let Some(ref mut api) = active_api {
                for tc in sess.drain_emitted_tool_calls() {
                    if api.stream {
                        let ev = openai::format_sse_tool_call_chunk(
                            &api.req_id,
                            api.created,
                            &api.model,
                            api.sent_tc_count,
                            &tc,
                        );
                        net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
                        api.sent_tc_count += 1;
                    }
                    api.tool_calls.push(tc);
                }
                let prev_len = api.raw_text.len();
                if let Some(ref piece) = step.piece {
                    api.raw_text.push_str(piece);
                }
                if let Some(cut) =
                    find_stop_sequence_incremental(&api.raw_text, prev_len, &api.stop)
                {
                    api.raw_text.truncate(cut);
                    sess.stop_for_sequence();
                    step.finished = true;
                }
                if api.stream && !step.finished {
                    let safe_end = compute_sse_safe_emit_end(
                        &api.raw_text,
                        api.emitted_bytes,
                        api.max_stop_hold,
                        api.external_tools,
                    );
                    if safe_end > api.emitted_bytes {
                        let delta = &api.raw_text[api.emitted_bytes..safe_end];
                        let ev = openai::format_sse_content_chunk(
                            &api.req_id,
                            api.created,
                            &api.model,
                            delta,
                        );
                        net::push_api_sse_chunk(api.conn_idx, ev.as_bytes());
                        api.emitted_bytes = safe_end;
                    }
                }
            }
            let now = cpu::now_nanos();
            let mut s = shared.borrow_mut();
            s.phase = sess.phase();
            s.llm_waiting_busy_cores = sess.is_waiting_on_busy_cores();
            s.perf = sess.metrics;
            if let Some(text) = step.piece {
                kprint!("{}", text);
                if let Some(last) = s.messages.last_mut()
                    && !last.is_user
                {
                    last.text.push_str(&text);
                    write_llm_stream_meta_into(
                        &mut last.meta,
                        sess.metrics.tokens_generated as u64,
                        sess.metrics.last_tok_per_sec_x10,
                        sess.metrics.last_gb_per_sec_x10,
                    );
                }
                s.request_scroll_to_bottom(false);
            } else if sess.is_hidden_thinking()
                && let Some(last) = s.messages.last_mut()
                && !last.is_user
                && last.text.is_empty()
            {
                write_llm_thinking_meta_into(&mut last.meta, sess.metrics.tokens_generated as u64);
            }
            if step.finished {
                kprintln!("");
                if let Some(last) = s.messages.last_mut()
                    && !last.is_user
                {
                    write_llm_finished_meta_into(
                        &mut last.meta,
                        sess.metrics.tokens_generated as u64,
                        sess.metrics.last_tok_per_sec_x10,
                        sess.metrics.last_gb_per_sec_x10,
                        sess.metrics.last_ttft_ms,
                    );
                }
                if let Some(api) = active_api.take() {
                    finish_active_api(api, sess);
                }
                s.request_scroll_to_bottom(false);
                s.thermal_pill = power::format_header_pill();
                s.notify();
                force_render = true;
            } else {
                let chat_win = &s.desktop.windows[desktop::AppId::Chat.index()];
                let chat_visible = chat_win.open
                    && !chat_win.minimized
                    && chat_win.workspace == s.desktop.active_ws;
                let cadence_ns = if active_api.is_some() && !chat_visible {
                    250_000_000
                } else {
                    66_000_000
                };
                if now.saturating_sub(last_stream_render_ns) >= cadence_ns || input::has_pending() {
                    // Throttle streaming UI redraws (~15 Hz interactive, ~4 Hz headless API)
                    // and record timestamp AFTER render so desktop painting never stalls GPU decode.
                    local_time::write_clock_text_into(&mut clock_scratch);
                    set_str_in_place(&mut s.desktop.clock_text, &clock_scratch);
                    s.desktop.gpu = gpu_bridge::desktop_status();
                    let _ = s.desktop.expire_toast(now);
                    s.thermal_pill = power::format_header_pill();
                    s.notify();
                    force_render = true;
                }
            }
        } else {
            nvgpu_exec::set_compute_boost(false);
            // Caret blink + clock & GPU status sync every 550ms while idle
            let now = cpu::now_nanos();
            if now.saturating_sub(last_blink_ns) >= 550_000_000 {
                last_blink_ns = now;
                local_time::write_clock_text_into(&mut clock_scratch);
                let gr = model_has_gpu();
                let mut s = shared.borrow_mut();
                let mut changed = false;
                if s.desktop.clock_text != clock_scratch {
                    s.desktop.clock_text.clear();
                    s.desktop.clock_text.push_str(&clock_scratch);
                    changed = true;
                }
                let gpu = gpu_bridge::desktop_status();
                let next_gpu_status = effective_gpu_status_str(gr, gpu);
                if s.desktop.gpu != gpu {
                    s.desktop.gpu = gpu;
                    changed = true;
                }
                if s.gpu_ready != gr || s.gpu_status != next_gpu_status {
                    apply_session_summary(&mut s.sys, session.as_ref());
                    s.gpu_ready = gr;
                    set_str_in_place(&mut s.gpu_status, next_gpu_status);
                    changed = true;
                }
                if s.desktop.expire_toast(now) {
                    changed = true;
                }
                if s.desktop.active_input != desktop::InputTarget::None {
                    s.caret_visible = !s.caret_visible;
                    changed = true;
                }
                if changed {
                    s.notify();
                }
            }
        }

        apply_tool_completions(
            &shared,
            &mut need_full_repaint,
            &mut hold_static_canvas,
            &mut force_render,
        );

        force_render |= old_memory::poll(&shared)
            | links::poll(&shared)
            | documents::poll(&shared)
            | intents::poll_kept_opens(&shared);
        force_render |=
            open_wait::poll(&shared) | notices::poll(&shared) | local_time::poll(&shared);
        force_render |=
            disk_space::poll(&shared) | unsaved_files::poll(&shared) | last_save::poll(&shared);

        // 4. Sync LLM-created `/ram/*.cs` apps + thermal/P-state/fan tick
        let cur_ram_rev = cranscript::ram_files_rev();
        if cur_ram_rev != last_ram_rev {
            last_ram_rev = cur_ram_rev;
            let scripts = cranscript::ram_scripts();
            let mut s = shared.borrow_mut();
            if s.ai_scripts != scripts {
                s.ai_scripts = scripts;
                s.notify();
                force_render = true;
            }
        }
        let windows_launch_rev = win_agent_host::pending_launch_revision();
        if windows_launch_rev != last_windows_launch_rev {
            last_windows_launch_rev = windows_launch_rev;
            check_windows_notices = true;
            shared.borrow_mut().notify();
            force_render = true;
        }
        let temp_disk_rev = svm_uefi::temp_disk_revision();
        if temp_disk_rev != last_temp_disk_rev {
            last_temp_disk_rev = temp_disk_rev;
            shared.borrow_mut().notify();
            force_render = true;
        }
        let cur_wifi_rev = wifi::ui_revision();
        let cur_net_rev = net::interfaces_revision();
        if cur_wifi_rev != last_wifi_rev || cur_net_rev != last_net_rev {
            last_wifi_rev = cur_wifi_rev;
            last_net_rev = cur_net_rev;
            let live = wifi::status_info();
            let mut s = shared.borrow_mut();
            let was_inflight = matches!(
                s.wifi.notice,
                cranos_runtime::wifi::notice::WifiUiNotice::Connecting { .. }
                    | cranos_runtime::wifi::notice::WifiUiNotice::Scanning
            );
            let toast = s.wifi.notice.reconcile(live.as_live_status());
            let notice_changed = was_inflight
                && matches!(
                    s.wifi.notice,
                    cranos_runtime::wifi::notice::WifiUiNotice::None
                );
            if let Some(msg) = toast {
                s.desktop.show_toast(msg, cpu::now_nanos());
            }
            let sys_win = &s.desktop.windows[desktop::AppId::Triage.index()];
            let network_visible = sys_win.open
                && !sys_win.minimized
                && sys_win.workspace == s.desktop.active_ws
                && s.system_tab == system_ui::SystemTab::Network;
            if network_visible || notice_changed {
                s.notify();
                force_render = true;
            }
        }
        let button = buttons::poll(cpu::now_nanos());
        if button.is_some() {
            idle.used(cpu::now_nanos());
        }
        match button {
            Some(Event::Brighter) => brightness_key = Some(true),
            Some(Event::Darker) => brightness_key = Some(false),
            Some(event) => {
                let lid_action = if event == Event::Lid {
                    let external_display = vram_arbiter::live_scanout_geometry().2 > 1;
                    battery_power_policy::on_lid_event(external_display)
                } else {
                    cranos_runtime::battery_power_policy::LidAction::Ignore
                };
                match cranos_runtime::acpi_sleep::route_hardware_button_event(
                    event,
                    lock_screen::is_shown(),
                    lid_action,
                ) {
                    cranos_runtime::acpi_sleep::HardwareButtonAction::AskPowerOff => {
                        shared
                            .borrow_mut()
                            .actions
                            .push(UiAction::AskEnd(Goal::PowerOff));
                    }
                    cranos_runtime::acpi_sleep::HardwareButtonAction::SleepS3 => {
                        run_sleep_request(&shared, &mut idle, event == Event::Lid);
                        force_render = true;
                    }
                    cranos_runtime::acpi_sleep::HardwareButtonAction::LockAndBlank => {
                        let _ = lock_screen::lock();
                        idle.darken();
                        force_render = true;
                    }
                    cranos_runtime::acpi_sleep::HardwareButtonAction::None => {}
                }
            }
            None => {}
        }
        if s3_sleep::take_resume_repaint() {
            idle.used(cpu::now_nanos());
            if dark {
                dark = false;
                fb::set_dark(false);
            }
            if sync_cover(&mut cover, &mut ui, &hw_fb, ui_scale, &ui_fonts, dark) {
                key_tracker.forget_host_keys();
                delete_held = false;
            }
            need_full_repaint = true;
            force_render = true;
        }
        let looks_at_brightness =
            shared.borrow().desktop.power_menu_open || brightness_key.is_some();
        let new_brightness = brightness::poll(cpu::now_nanos(), looks_at_brightness, dark);
        // The first press waits until the GPU has told its brightness.
        if let Some(percent) = brightness_key.and_then(brightness::step) {
            brightness_key = None;
            let mut s = shared.borrow_mut();
            s.desktop.show_toast(
                format_u64_wrapped("Brightness ", u64::from(percent), " %"),
                cpu::now_nanos(),
            );
            s.notify();
        }
        if new_brightness {
            shared.borrow_mut().notify();
        }
        if let Some(change) = battery::poll(cpu::now_nanos()) {
            let mut s = shared.borrow_mut();
            if let Some(warning) = change.warning {
                s.desktop
                    .show_toast_for(warning, cpu::now_nanos(), 12_000_000_000);
            }
            s.notify();
        }
        let busy_loading = active_model_load.is_active();
        let busy_session = session.as_ref().is_some_and(LlmSession::is_busy);
        let _ = svm_smp::reap_drained_workers_if_any();
        power::note_start(live_window::is_starting() || win_agent_host::is_waited_for());
        let pill_changed = power::tick(busy_session || busy_loading);
        // Poll the sensor while a reply waits, but give the desktop its normal idle loop.
        let busy_streaming = session.as_ref().is_some_and(LlmSession::can_step);
        let cooling = busy_session
            && session
                .as_ref()
                .is_some_and(|s| s.inference().gpu_cooling());
        if shared.borrow().llm_gpu_cooling != cooling {
            let mut s = shared.borrow_mut();
            s.llm_gpu_cooling = cooling;
            s.notify();
            force_render = true;
        }
        if pill_changed {
            let pill = power::format_header_pill();
            let mut s = shared.borrow_mut();
            if s.thermal_pill != pill {
                s.thermal_pill = pill;
                if !busy_streaming {
                    s.notify();
                }
            }
        }

        let checks_password = lock_screen::work();
        let when = system_config::idle();
        // A person with a film or a headset does not use the keyboard.
        let watches =
            hda::is_playing() || vr_host::is_busy() || live_window::has_fullscreen_v2_window();
        if idle.poll(cpu::now_nanos(), when, watches) && when.lock {
            lock_screen::lock();
        }
        if core::mem::replace(&mut dark, idle.is_dark()) != dark {
            kprintln!("[idle] display {}", if dark { "off" } else { "on" });
            fb::set_dark(dark);
        }
        if sync_cover(&mut cover, &mut ui, &hw_fb, ui_scale, &ui_fonts, dark) {
            need_full_repaint = true;
            key_tracker.forget_host_keys();
            delete_held = false;
        }
        #[cfg(feature = "desktop-demo")]
        let active_demo = demo_ui.is_some();
        #[cfg(not(feature = "desktop-demo"))]
        let active_demo = false;
        let allow_fast_blit = !active_demo && !need_full_repaint && !force_render;
        if live_window::sync(
            &mut shared.borrow_mut(),
            &mut hw_fb,
            &mut ui,
            cursor_moved,
            allow_fast_blit,
        ) {
            force_render = true;
        }
        if desktop_bridge::sync_on_bsp(&mut shared.borrow_mut()) {
            force_render = true;
        }
        if live_window::take_move_drag_request()
            && let Some(ws) = live_window::dedicated_guest_window_state()
            && ui.start_move_drag_by_state(ws)
        {
            force_render = true;
        }
        if let Some(v2_hid) = live_window::take_v2_move_drag_request()
            && let Some(ws) = live_window::v2_window_state(v2_hid)
            && ui.start_move_drag_by_state(ws)
        {
            force_render = true;
        }
        if vm_snapshot_store::load_percent_changed() {
            shared.borrow_mut().notify();
            force_render = true;
        }
        if let Some(msg) = svm_uefi::take_temp_disk_fatal_notice()
            .or_else(svm_uefi::take_error_toast)
            .or_else(cranpose_services_host::take_toast)
            .or_else(zygote_bridge::take_notice)
            .or_else(|| {
                if !check_windows_notices || !shared.borrow().desktop.toast_text.is_empty() {
                    return None;
                }
                // Drain one notice per toast interval. An empty queue sleeps until its next change.
                let notice = win_agent_host::take_launch_failure_notice();
                check_windows_notices = notice.is_some();
                notice
            })
        {
            let mut s = shared.borrow_mut();
            s.desktop.show_toast(msg, cpu::now_nanos());
            s.notify();
            force_render = true;
        }
        {
            static LAST_MENU_HOST_REV: core::sync::atomic::AtomicU64 =
                core::sync::atomic::AtomicU64::new(0);
            let cur_menu_rev = cranpose::menu_host::revision();
            if cur_menu_rev != LAST_MENU_HOST_REV.load(core::sync::atomic::Ordering::Relaxed) {
                LAST_MENU_HOST_REV.store(cur_menu_rev, core::sync::atomic::Ordering::Relaxed);
                shared.borrow_mut().notify();
                force_render = true;
            }
        }
        {
            static LAST_CLIP_REV: core::sync::atomic::AtomicU64 =
                core::sync::atomic::AtomicU64::new(0);
            let cur_clip_rev = clipboard::revision();
            if cur_clip_rev != LAST_CLIP_REV.load(core::sync::atomic::Ordering::Relaxed) {
                LAST_CLIP_REV.store(cur_clip_rev, core::sync::atomic::Ordering::Relaxed);
                shared.borrow_mut().notify();
                force_render = true;
            }
        }
        let apps_changed = interactive::poll() | native::poll();
        let guests_changed = zygote_bridge::take_change();
        if tasks::poll() || apps_changed || guests_changed || compose_rt::take_needs_recompose() {
            shared.borrow_mut().notify();
            force_render = true;
        } else if compose_rt::has_active_animations() {
            static LAST_COMPOSE_ANIM_NS: core::sync::atomic::AtomicU64 =
                core::sync::atomic::AtomicU64::new(0);
            let now_anim = cpu::now_nanos();
            let prev = LAST_COMPOSE_ANIM_NS.load(core::sync::atomic::Ordering::Relaxed);
            if now_anim.saturating_sub(prev) >= 16_000_000 {
                LAST_COMPOSE_ANIM_NS.store(now_anim, core::sync::atomic::Ordering::Relaxed);
                let visible = {
                    let s = shared.borrow();
                    let w = &s.desktop.windows[desktop::AppId::ComposeApp.index()];
                    w.open && !w.minimized && w.workspace == s.desktop.active_ws
                };
                if visible {
                    shared.borrow_mut().notify();
                    force_render = true;
                }
            }
        }

        // 5. Tick Cranpose and blit dirty rects to the PAT WC GOP framebuffer
        hda::poll();
        #[cfg(feature = "desktop-demo")]
        demo_host::poll_audio();
        cranpose_platform::poll_audio_input();
        if let Some(cover) = &mut cover {
            cover.poll(dark);
            if need_full_repaint {
                repaint_full_cranpose(cover.host(), &mut hw_fb, cursor_moved);
            } else {
                render_cranpose_frame(cover.host(), &mut hw_fb, cursor_moved);
            }
        } else if active_demo {
            #[cfg(feature = "desktop-demo")]
            if let Some(ref mut d_ui) = demo_ui {
                match d_ui {
                    demo_host::DemoSession::Cpu(demo_host) => {
                        render_cranpose_frame(demo_host, &mut hw_fb, cursor_moved);
                    }
                    #[cfg(feature = "wgpu-custom")]
                    demo_host::DemoSession::Gpu(gpu_demo) => {
                        if gpu_demo.tick() && cursor_moved {
                            hw_fb.draw_cursor_direct(cursor_x as u32, cursor_y as u32, true);
                        }
                    }
                }
            }
        } else if need_full_repaint {
            if hold_static_canvas {
                hold_live_canvas_until_input(&mut hw_fb);
            }
            if repaint_full_cranpose(&mut ui, &mut hw_fb, cursor_moved) {
                trace.presented(response, tsc_hz);
            }
        } else if !busy_streaming || force_render {
            if render_cranpose_frame(&mut ui, &mut hw_fb, cursor_moved) {
                trace.presented(response, tsc_hz);
            }
            let mut post_raise = false;
            if let Some((_, ws)) = live_window::take_v2_pending_raise() {
                post_raise |= ui.raise_window_by_state(ws);
            }
            if let Some(ws) = live_window::take_pending_guest_raise() {
                post_raise |= ui.raise_window_by_state(ws);
            }
            if post_raise {
                render_cranpose_frame(&mut ui, &mut hw_fb, cursor_moved);
            }
            let need_scroll = {
                let mut s = shared.borrow_mut();
                if s.auto_scroll_requested {
                    s.auto_scroll_requested = false;
                    s.pin_to_bottom && s.scroll_to_end()
                } else {
                    false
                }
            };
            if need_scroll {
                render_cranpose_frame(&mut ui, &mut hw_fb, cursor_moved);
            }
            if busy_streaming {
                last_stream_render_ns = cpu::now_nanos();
            }
            if power::snapshot().is_hypervisor {
                let diag = ui.debug_summary();
                if diag != last_host_diag {
                    kprintln!("[cranpose-host] desktop {}", diag);
                    last_host_diag = diag;
                }
            }
        }

        // Always drain real input and present its effects before another
        // device probe. Never sleep between startup passes. Report readiness
        // only after the full catalog is available to clients.
        if let Some(startup) = deferred.as_mut() {
            if startup.pending() {
                startup.step(boot_info, &mut trace);
                // Even the last NIC probe must yield before catalog
                // publication, the timing report and the first VR poll.
                continue;
            }
            if start_gpu && !gpu_user_unloaded && !nvgpu::is_ready() {
                start_gpu = false;
                start_boot_gpu_by_policy(&shared, &mut ui, &mut hw_fb, cursor_moved);
                trace.mark("gpu");
                continue;
            }
            if !defer_zims {
                tools_look::kiwix_discover_silent(true);
            }
            trace.mark("archives");
            {
                let mut s = shared.borrow_mut();
                s.ext4_count = startup.ext4;
                s.ntfs_count = startup.ntfs;
                s.usb_hid_count = xhci::hid_device_count();
                s.sys.input_summary = startup.input_summary();
                s.sys.storage_summary = startup.storage_summary();
                s.esp_count = fat32::esp_count();
                s.sys.audio_summary = startup.audio_summary();
                s.sys.net_summary = net::summary_line();
                s.sys.link = net::desktop_link();
                if startup.models_scanned {
                    s.discovered_models = core::mem::take(&mut startup.models);
                    s.models_scanned = true;
                }
                startup::Startup::load_root(&mut s);
                local_time::find_zone();
                program_icons::look_again();
                keyboard::find_layouts();
                disk_look::start();
                s.notify();
            }
            deferred = None;
            net::enable_listeners();
            mark_ready(&mut trace, session.is_some());
            watchdog_activity_ns = cpu::now_nanos();
        }

        // Only a completed input pass after startup may certify this boot.
        for surface in live_window::poll_pending_closes(cpu::now_nanos()) {
            #[cfg(feature = "wgpu-custom")]
            crate::wgpu_custom::revoke_surface_shaders(surface);
            // The program can show a question now. The next pass opens the common window for it.
            if live_window::focus_surface(surface) {
                shared.borrow_mut().notify();
            }
        }
        kept_cards::poll();
        if mem::poll_pending_model_arena_release() {
            let mut s = shared.borrow_mut();
            let gpu_ready = model_has_gpu();
            s.gpu_ready = gpu_ready;
            set_str_in_place(
                &mut s.gpu_status,
                effective_gpu_status_str(gpu_ready, gpu_bridge::desktop_status()),
            );
            s.notify();
        }
        if warm_handoff::is_ready_to_execute() {
            active_model_load.cancel(&shared, "Warm kernel handoff");
            if session.take().is_some() || mem::is_model_arena_release_pending() {
                mem::release_model_arena();
            }
            warm_handoff::execute_pending_if_ready();
        }
        session_end::poll_quits();
        if let Some(goal) = session_end::poll(idle.rests_ns(cpu::now_nanos())) {
            let how = if goal == Goal::PowerOff {
                "power off"
            } else {
                "reboot"
            };
            kprintln!("[cranos] Clean teardown and {how}...");
            interactive::checkpoint();
            active_model_load.cancel(&shared, "System shutting down");
            if session.take().is_some() || mem::is_model_arena_release_pending() {
                mem::release_model_arena();
            }
            card_test::run_before(goal);
            cpu::finish(goal);
        }
        if let Some(action) = session_end::take_show() {
            let mut s = shared.borrow_mut();
            s.actions.push(action);
            s.notify();
        }
        let panels = session_end::panels();
        if panels != end_panels {
            end_panels = panels;
            shared.borrow_mut().notify();
        }
        let panels = ended_programs::panels();
        if panels != ended_panels {
            ended_panels = panels;
            shared.borrow_mut().notify();
        }
        if certify_trial && deferred.is_none() {
            certify_trial = false;
            boot_slots::record_health();
        }
        trace.report(tsc_hz, tsc_source, pci_buses);

        // Hard thermal safety yield only above emergency limits (CPU >= 97 C or GPU >= 91 C).
        let offbsp_llm_inflight = session
            .as_ref()
            .is_some_and(LlmSession::has_inflight_cpu_job);
        if busy_streaming && !offbsp_llm_inflight {
            let cool_ms = power::thermal_cooldown_ms();
            if cool_ms > 0 {
                let until = cpu::now_nanos() + cool_ms * 1_000_000;
                while cpu::now_nanos() < until {
                    fb::pump_live_mid_inference();
                    smp::idle_wait_tick();
                }
            }
        } else if !guest_busy
            && !checks_password
            && !active_model_load.wants_immediate_poll()
            && !session
                .as_ref()
                .is_some_and(LlmSession::wants_bg_upload_poll)
            && !net::has_pending_tx()
            && !warm_handoff::has_pending()
            && !vr_host::is_busy()
            && !svm_uefi::is_on_desktop_core()
            && !saving
            && !xhci::keeps_awake()
            && !spare_work::is_busy()
            && !nvme::background::ready_before_idle()
        {
            if !offbsp_llm_inflight && !busy_loading {
                memory_check::turn();
                memory_check::tell(&shared);
            }
            if net::arm_rx_irq_for_idle() {
                smp::idle_wait_tick();
                net::on_idle_wake();
            }
        }
    }
}
