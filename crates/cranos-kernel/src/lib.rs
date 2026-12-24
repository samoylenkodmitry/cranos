#![no_main]

extern crate alloc;

mod acpi;
mod adb;
mod ahci;
mod app_installer;
mod app_registry;
mod audio;
mod battery;
mod blk_channel;
mod block;
mod boot_slots;
mod boot_trace;
mod brightness;
mod buttons;
mod startup;
mod build_job;
mod build_service;
mod clipboard;
mod launcher;
mod live_window;
mod keyboard;
mod local_time;
mod compose_rt;
mod core_tls;
mod cpu;
mod cranpose_host;
pub mod cranpose_services_host;
mod cranscript;
mod crash_log;
#[cfg(feature = "desktop-demo")]
mod demo_host;
mod desktop;
mod desktop_apps;
mod desktop_bridge;
mod dock_ui;
mod elf_loader;
mod elf_store;
pub mod embedded_apps;
mod exfat;
mod ext4;
mod fat32;
mod fb;
mod fields;
mod file_claim;
mod file_ops;
mod files_ui;
mod forensics;
mod gdt;
mod gpu_bridge;
mod guest_clock;
mod vr_games;
mod gpu_hal;
mod gpu_status;
mod hda;
mod home_mark;
mod hw_watchdog;
mod hwids;
mod idt;
mod i2c_hid;
mod input;
mod guest_requests;
mod intents;
mod links;
mod iommu;
mod iso9660;
mod kvm;
mod llm_session;
mod lock_screen;
mod mem;
mod memory_check;
mod net;
mod net_tasks;
mod npt;
mod ntfs;
mod notices;
mod nvgpu;
mod nvgpu_3d;
mod nvgpu_3d_shaders;
mod nvgpu_dflash2;
mod nvgpu_exec;
mod nvgpu_kernels;
mod nvgpu_llm;
mod nvgpu_qwen4;
mod nvgpu_qwen4_b_kernels;
mod nvgpu_qwen4_cache;
mod nvgpu_qwen4_v2_kernels;
mod gpu_compositor;
mod nvgpu_ui;
mod nvgpu_ui_kernels;
mod nvme;
mod open_wait;
mod openai;
mod pal;
mod pass_time;
mod pci;
mod pci_passthrough;
mod persist;
mod power;
mod ps2;
mod reopen;
mod ring0;
mod svm;
mod svm_mmio;
mod svm_smp;
mod svm_uefi;
mod win_agent_host;
mod sandbox;
mod search_index;
mod serial;
mod smp;
mod smp_selftest;
mod storage_bridge;
mod vm_snapshot_host;
mod vm_snapshot_store;
mod zygote_bridge;
mod sync;
mod system_config;
mod system_ui;
mod cranvr_ui;
mod tls;
mod tasks;
mod interactive;
mod app_window;
mod applications;
mod native;
mod private_volume;
mod guest_volume;
mod services;
mod session_end;
mod process;
mod program_icons;
mod worker;
mod dev_loop;
mod driver_host;
mod driver_service;
mod toolchain;
mod tools;
mod shell_ui;
mod ui;
mod ui_kit;
mod app_views;
mod remote_window;
#[cfg(feature = "wgpu-custom")]
mod render_bench;
mod virtio_gpu;
mod vfs_ro;
mod wifi;
mod vr_bench;
mod vr_captures;
mod vr_host;
mod vr_menu;
mod vr_runtime;
mod vram_arbiter;
mod vulkan_host;
mod web;
#[cfg(feature = "wgpu-custom")]
mod wgpu_custom;
#[cfg(feature = "wgpu-custom")]
mod wgpu_host;
mod xapian;
mod xhci;
mod zim;

use alloc::rc::Rc;
use core::arch::asm;
use std::sync::atomic::{AtomicU64, Ordering};

use cranos_boot_info::{BOOT_INFO_MAGIC, BootInfo};
use cranos_runtime::acpi_events::Event;
use cranos_runtime::idle::Idle;
use cranos_runtime::reopen::Item;
use cranos_runtime::session_end::{Goal, Origin, Wish};
use cranos_runtime::system_config::{BootApp, container_key};
use cranpose_app_shell::RootId;
use cranpose_services::SystemTheme;

use crate::cranpose_host::{
    CranposeHost, KeyEventType, Modifiers, PointerButton, WHEEL_PX_PER_NOTCH,
};

use crate::input::{InputEvent, KeyCode};
use crate::llm_session::{LlmSession, PerfMetrics, SessionPhase};
use crate::ui::{
    ChatMessage, CranosApp, ModelLoadProgress, SystemSummary, UiAction, UiHandle, UiShared,
};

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
    /// `shortcut` is the same key with its Latin letter.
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
    UnhandledKeyDown {
        key: KeyCode,
        ctrl: bool,
        alt: bool,
    },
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

/// Opens or closes the lock screen or the black picture over the desktop. Returns `true` after a change.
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
        for button in [PointerButton::Primary, PointerButton::Secondary, PointerButton::Middle] {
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

/// `GET /desktop/controls`: the visible controls, front to back, in desktop units.
fn controls_json(controls: &[cranpose_host::ScreenControl]) -> String {
    let flag = |v: Option<bool>| v.map_or("null", |on| if on { "true" } else { "false" });
    let mut out = String::from("{\"controls\":[");
    for (i, c) in controls.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        out.push_str(&format!(
            "{{\"window\":\"{}\",\"window_id\":{},\"owner\":\"{}\",\"label\":\"{}\",\"tag\":\"{}\",\"x\":{:.1},\"y\":{:.1},\"w\":{:.1},\"h\":{:.1},\"clickable\":{},\"enabled\":{},\"selected\":{},\"toggled\":{},\"focused\":{},\"reachable\":{}}}",
            tools::json_escape(&c.window),
            c.window_id,
            c.owner,
            tools::json_escape(&c.label),
            tools::json_escape(&c.tag),
            c.x,
            c.y,
            c.w,
            c.h,
            c.clickable,
            c.enabled,
            flag(c.selected),
            flag(c.toggled),
            c.focused,
            c.reachable,
        ));
    }
    out.push_str("]}\n");
    out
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
        let mut exit = false;
        while let Some(keyed) = input::pop_key(polled_ns) {
            match keyed.event {
                // The key that opened the picture can still be down.
                InputEvent::KeyDown { .. } if keyed.repeat => {}
                InputEvent::KeyDown { .. }
                | InputEvent::MouseButton { pressed: true, .. } => {
                    exit = true;
                }
                _ => {}
            }
        }
        if exit {
            break;
        }
        power::tick(false);
        smp::idle_wait_tick();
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
                                            PointerEventKind::Enter => ev_p.borrow_mut().push("p:in"),
                                            PointerEventKind::Exit => ev_p.borrow_mut().push("p:out"),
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
                            Box(Modifier::empty().size_points(16.0, 32.0), BoxSpec::default(), || {});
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
                pane_mod = pane_mod.window(WindowConfig::borderless_for_state("STPane", pane_state));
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
    let tearoff_ok = tearoff_count == 3 && tearoff_val == 42 && redock_count == 2 && redock_val == 42;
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
            sys.model_detail = if s.is_moe() {
                let (used, total) = s.experts_info();
                format!(
                    "{} [{}]  |  {}P/{}L MoE {}/{}  |  {} MiB in 1GiB pages  |  {} ms  |  {}c prefill / {}c decode  |  RouteCrack 2.0",
                    s.model_name(),
                    s.model_arch(),
                    s.physical_layers(),
                    s.logical_layers(),
                    used,
                    total,
                    s.model_size_mib(),
                    s.parse_ms,
                    s.worker_count(),
                    s.decode_worker_count(),
                )
            } else {
                format!(
                    "{} [{}]  |  {} MiB resident in 1GiB pages  |  parsed in {} ms  |  {} inference P-cores",
                    s.model_name(),
                    s.model_arch(),
                    s.model_size_mib(),
                    s.parse_ms,
                    s.worker_count()
                )
            };
            sys.model_name = format!("{} ({} MiB)", s.model_name(), s.model_size_mib());
            sys.model_detail.push_str(&format!("  |  {}", s.backend()));
            sys.has_model = true;
            sys.is_looped = s.is_looped();
            sys.has_routecrack = s.has_routecrack();
            sys.has_tools = s.supports_tools();
        }
        None => {
            sys.model_name = String::from("No Model Loaded");
            sys.model_detail = String::from(
                "Choose a discovered GGUF model from NVMe SSD or place /model.gguf on a FAT32 USB drive",
            );
            sys.has_model = false;
            sys.is_looped = false;
            sys.has_routecrack = false;
            sys.has_tools = false;
        }
    }
}

fn effective_gpu_status(bare_metal_ready: bool, venus_gpu: gpu_status::GpuStatus) -> String {
    if bare_metal_ready {
        if nvgpu_ui::is_ready() {
            String::from("RTX 2070 · LLM + DMA")
        } else {
            String::from("RTX 2070 · LLM Compute")
        }
    } else if !matches!(venus_gpu, gpu_status::GpuStatus::Idle | gpu_status::GpuStatus::Failed) {
        String::from("RTX 2070 · Venus")
    } else if nvgpu::has_supported_gpu() {
        String::from("RTX 2070 · Auto")
    } else {
        String::from("CPU mode")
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
        s.gpu_status = effective_gpu_status(false, gpu_bridge::desktop_status());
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
        s.gpu_status = String::from("Activating RTX GPU...");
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
            s.gpu_status = effective_gpu_status(true, gpu_bridge::desktop_status());
            s.load_error = None;
            s.notify();
            true
        }
        Err(e) => {
            kprintln!("[nvgpu] init skipped/failed: {}", e);
            let mut s = shared.borrow_mut();
            s.gpu_ready = false;
            s.gpu_status = if record_error {
                String::from("GPU init failed")
            } else {
                effective_gpu_status(false, gpu_bridge::desktop_status())
            };
            if record_error {
                s.desktop
                    .show_toast(format!("The graphics card did not start. The processor does its work: {e}"), cpu::now_nanos());
                s.load_error = Some(e);
            }
            s.notify();
            false
        }
    };
    render_cranpose_frame(ui, hw_fb, show_cursor);
    ok
}

fn ensure_gpu_compute_for_llm(
    shared: &Rc<std::cell::RefCell<UiShared>>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) -> bool {
    if nvgpu::is_ready() {
        return true;
    }
    if power::snapshot().is_hypervisor || !nvgpu::has_supported_gpu() {
        return false;
    }
    // If an idle non-display GPU-service micro-VM is holding the RTX slot, stop it cleanly
    // before initializing bare-metal GSP compute for LLM inference.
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
                let mut s = shared.borrow_mut();
                s.gpu_ready = false;
                s.gpu_status = effective_gpu_status(false, gpu_bridge::desktop_status());
                s.desktop.show_toast(
                    format!("The model runs on the processor. A Linux app uses the graphics card: {reason}"),
                    cpu::now_nanos(),
                );
                s.notify();
                return false;
            }
            Ok(false) => {}
        }
    }
    init_gpu_and_update_ui(shared, ui, hw_fb, show_cursor, true)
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

/// Every session publishes the same model, capability and resource state.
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
    kprintln!("[MODEL_READY] boot_ms={} model='{}' backend={} tools={} fallback_reason={}",
        ready_ms, sess.model_name(), backend, s.tools_enabled,
        reason.unwrap_or("none"));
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

/// Who gets a key that a person pressed.
#[derive(PartialEq)]
enum KeyReader {
    /// The built-in window in front, for its text field or for the list of Files.
    Window,
    /// The control or the window that has the focus of Cranpose.
    Cranpose,
    Nobody,
}

/// Return opens, sends and presses only once, like Space on a control with the ring. In the editor Return
/// makes a new line for each repeat.
fn takes_repeat(s: &ui::UiShared, key: KeyCode) -> bool {
    match key {
        KeyCode::Enter => s.desktop.active_input == desktop::InputTarget::EditorBody,
        KeyCode::Char(' ') => !cranpose_ui::keyboard_focus_visible(),
        _ => true,
    }
}

/// Finds the reader of `key`.
///
/// Cranpose would move its own focus with an arrow key. It would press the control that the Tab key
/// reached last with Return or Space. A click hides the ring of that control, but the control keeps
/// the focus. So these keys press a control only while it shows the ring.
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
    let in_front = |id| ui.active_window_state().is_some_and(|state| desktop_apps::is_builtin_window_state(id, state));
    let reads = match key {
        KeyCode::Tab => input == desktop::InputTarget::EditorBody,
        KeyCode::Up | KeyCode::Down if s.desktop.is_focused(desktop::AppId::Files) => true,
        _ => presses || typing,
    };
    if reads && s.desktop.focused().is_some_and(in_front) { KeyReader::Window } else { KeyReader::Cranpose }
}

fn is_builtin_window(id: desktop::AppId, title: &str, state: Option<cranpose::WindowState>) -> bool {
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

/// Opens the window of a built-in app and brings it to the front.
fn open_builtin_window(ui: &mut CranposeHost, shared: &Rc<core::cell::RefCell<ui::UiShared>>, id: desktop::AppId) {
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

/// Opens the page with all containers in the common window of the guests.
fn open_containers(ui: &mut CranposeHost, shared: &Rc<core::cell::RefCell<ui::UiShared>>) {
    live_window::show_containers();
    {
        let mut s = shared.borrow_mut();
        s.desktop.bring_to_front(desktop::AppId::Guest);
        s.notify();
    }
    let _ = raise_builtin_window(ui, desktop::AppId::Guest);
}

fn refresh_app_open_state(shared: &Rc<core::cell::RefCell<ui::UiShared>>, id: desktop::AppId) {
    if id == desktop::AppId::Triage {
        let tab = shared.borrow().system_tab;
        if tab == system_ui::SystemTab::Triage && shared.borrow().triage_report.is_empty() {
            shared.borrow_mut().triage_report = forensics::triage_report();
        }
        let storage = system_config::discover_storage_snapshot();
        let (outputs, vdisps) = if tab == system_ui::SystemTab::Displays {
            (
                Some(gpu_bridge::display_outputs_snapshot().map(Rc::new)),
                Some(Rc::new(vr_host::virtual_displays_summary())),
            )
        } else {
            (None, None)
        };
        let mut s = shared.borrow_mut();
        s.storage_snapshot = storage;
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
    pending: Vec<BootApp>,
    net_deadline_ns: Option<u64>,
    prewarmed_gpu: bool,
    warmed_base_pool: bool,
    base_pool_after_ns: u64,
    /// The programs of the last session did not take their turn yet.
    takes_list: bool,
}

impl BootAutostart {
    fn new(enabled: bool) -> Self {
        Self {
            pending: if enabled {
                system_config::boot_apps()
            } else {
                Vec::new()
            },
            net_deadline_ns: None,
            prewarmed_gpu: false,
            warmed_base_pool: !enabled || power::snapshot().is_hypervisor,
            base_pool_after_ns: cpu::now_nanos().saturating_add(3_000_000_000),
            takes_list: enabled,
        }
    }

    fn poll(
        &mut self,
        shared: &Rc<core::cell::RefCell<ui::UiShared>>,
        ui: &mut CranposeHost,
    ) -> bool {
        if core::mem::take(&mut self.takes_list) {
            reopen::take_list();
            self.pending.retain(|app| !reopen::opens(app));
        }
        let returned = self.open_returning(shared, ui);
        if self.pending.is_empty() {
            if !live_window::has_apps() {
                tools::renew_old_template();
            }
            if !self.warmed_base_pool && cpu::now_nanos() >= self.base_pool_after_ns {
                self.warmed_base_pool = true;
                if !live_window::has_apps() {
                    let catalog = live_window::catalog();
                    if let Some(primary) = catalog.iter().find(|e| {
                        e.vr_grant.is_none()
                            && !e.vrbus
                            && e.render != Some(cranos_runtime::render::Backend::DirectGpu)
                            && !cranos_runtime::app_model::is_demo_or_combo_entry(e)
                    }) {
                        let image = primary.image();
                        if !vm_snapshot_host::has_base_snapshot(image) {
                            match tools::warm_base_container(image) {
                                Ok(msg) => kprintln!("[base-pool] {msg}"),
                                Err(err) => kprintln!("[base-pool] skip auto-warm: {err}"),
                            }
                        }
                    }
                }
            }
            return returned;
        }
        let mut triggered_render = returned;
        for app in core::mem::take(&mut self.pending) {
            match self.open(&Item::usual(app.clone()), shared, ui) {
                Opening::Opened => triggered_render = true,
                Opening::Later => self.pending.push(app),
                Opening::Not => {}
            }
        }
        triggered_render
    }

    /// Opens the programs of the last session one after the other.
    fn open_returning(&mut self, shared: &Rc<core::cell::RefCell<ui::UiShared>>, ui: &mut CranposeHost) -> bool {
        reopen::place_windows({
            let s = shared.borrow();
            (s.desktop.workspace_w(), s.desktop.workspace_h())
        });
        let Some(item) = reopen::next() else { return false };
        match self.open(&item, shared, ui) {
            Opening::Opened => reopen::opened(item),
            Opening::Later => reopen::later(item),
            Opening::Not => {}
        }
        true
    }

    fn open(
        &mut self,
        item: &Item,
        shared: &Rc<core::cell::RefCell<ui::UiShared>>,
        ui: &mut CranposeHost,
    ) -> Opening {
        let now = cpu::now_nanos();
        match &item.app {
            BootApp::Builtin(b) => {
                let id = desktop::AppId::from_builtin_boot_app(*b);
                refresh_app_open_state(shared, id);
                let shows = {
                    let mut s = shared.borrow_mut();
                    s.desktop.open_or_focus(id);
                    if let Some(place) = item.places.first() {
                        reopen::place_builtin(&mut s.desktop, id, place);
                    }
                    s.notify();
                    s.desktop.is_visible(id)
                };
                if shows {
                    let _ = raise_builtin_window(ui, id);
                }
                kprintln!("[autostart] Opened built-in app {} at {}ms", b.id(), now / 1_000_000);
                Opening::Opened
            }
            BootApp::Container(key) => {
                let catalog = live_window::catalog();
                let Some(index) = catalog.iter().position(|e| container_key(e) == *key) else {
                    kprintln!("[autostart] Container '{key}' not found in LINUX.CFG; skipping");
                    return Opening::Not;
                };
                if live_window::is_app_running(index) {
                    return Opening::Not;
                }
                let entry = &catalog[index];
                if (entry.web || entry.vr_grant.is_some())
                    && let Err(opening) = self.waits_for_network(entry, shared, now)
                {
                    return opening;
                }
                let temporary = item.temporary || system_config::default_temporary(entry);
                reopen::prepare(item, entry);
                let res = tools::start_guest(Some(index), temporary);
                if res.starts_with("error:") {
                    kprintln!("[autostart] Container '{}' failed: {res}", entry.label);
                    let mut s = shared.borrow_mut();
                    s.desktop
                        .show_toast(cranos_runtime::user_message::app_launch_failure(&entry.label, &res), now);
                    s.notify();
                    return Opening::Not;
                }
                kprintln!(
                    "[autostart] Started container '{}' ({}, {}) at {}ms",
                    entry.label,
                    if temporary { "temporary" } else { "saved" },
                    res,
                    now / 1_000_000
                );
                if let Some(place) = item.places.iter().find(|place| place.common) {
                    let desktop = &mut shared.borrow_mut().desktop;
                    reopen::place_builtin(desktop, desktop::AppId::Guest, place);
                }
                open_builtin_window(ui, shared, desktop::AppId::Guest);
                Opening::Opened
            }
            BootApp::App(app_id) => match crate::app_registry::launch_app(app_id, None, shared) {
                Ok(msg) => {
                    kprintln!("[autostart] {msg} at {}ms", now / 1_000_000);
                    Opening::Opened
                }
                Err(err) => {
                    kprintln!("[autostart] App '{app_id}' failed: {err}");
                    Opening::Not
                }
            },
        }
    }

    /// A program with a network connection waits for the network, up to a limit after the start.
    fn waits_for_network(
        &mut self,
        entry: &cranos_runtime::linux_app::Entry,
        shared: &Rc<core::cell::RefCell<ui::UiShared>>,
        now: u64,
    ) -> Result<(), Opening> {
        let airgap = net::is_airgap();
        if !self.prewarmed_gpu && !airgap && entry.render == Some(cranos_runtime::render::Backend::Venus) {
            self.prewarmed_gpu = true;
            gpu_bridge::prewarm_service_if_idle();
        }
        if !airgap && net::guest::can_open(entry.web, entry.vr_grant) {
            return Ok(());
        }
        let deadline = *self.net_deadline_ns.get_or_insert(now.saturating_add(20_000_000_000));
        if !airgap && now < deadline {
            return Err(Opening::Later);
        }
        let why = if airgap { "air-gap mode" } else { "network unavailable" };
        let msg = format!("Autostart '{}' skipped: {why}", entry.label);
        kprintln!("[autostart] {msg}");
        let mut s = shared.borrow_mut();
        s.desktop.show_toast(msg, now);
        s.notify();
        Err(Opening::Not)
    }
}

/// The answer to an attempt to open a program at the start.
enum Opening {
    Opened,
    Later,
    Not,
}

#[allow(clippy::too_many_arguments)]
fn load_discovered_model(
    idx: usize,
    max_seq_len: usize,
    profile: cranos_runtime::boot_profile::BootProfile,
    shared: &Rc<std::cell::RefCell<UiShared>>,
    session: &mut Option<LlmSession>,
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) {
    let Some(model) = shared.borrow().discovered_models.get(idx).cloned() else {
        return;
    };

    if profile.backend != cranos_runtime::boot_profile::PreferredBackend::Cpu {
        let _ = ensure_gpu_compute_for_llm(shared, ui, hw_fb, show_cursor);
    }

    // Drop previous session and reclaim the 2 MiB-aligned physical Model Arena first.
    if session.is_some() {
        *session = None;
        mem::release_model_arena();
        net::set_active_model(None);
        net::record_model_unloaded();
        vram_arbiter::set_llm_loaded(false);
        let mut s = shared.borrow_mut();
        apply_session_summary(&mut s.sys, None);
        s.active_model_idx = None;
        s.messages.clear();
        s.perf = PerfMetrics::default();
        s.phase = SessionPhase::Idle;
    }

    let title = if model.title.is_empty() {
        model.filename.clone()
    } else {
        model.title.clone()
    };

    let arena_phys = match mem::acquire_model_arena(model.size_bytes as usize) {
        Ok(p) => p,
        Err(err) => {
            net::cancel_pending_api_prompt(err);
            net::set_queued_prompt_pending(false);
            net::record_boot_recovery(err, false);
            kprintln!("[llm] Model arena error for {}: {}", model.path, err);
            let mut s = shared.borrow_mut();
            s.queued_prompt.cancel();
            s.load_error = Some(String::from(err));
            s.loading_progress = None;
            s.notify();
            return;
        }
    };

    {
        let mut s = shared.borrow_mut();
        s.queued_prompt.cancel();
        net::set_queued_prompt_pending(false);
        s.load_error = None;
        s.loading_progress = Some(ModelLoadProgress {
            title: title.clone(),
            path: model.display_path(),
            done_bytes: 0,
            total_bytes: model.size_bytes,
            mb_per_sec: 0,
            stage: String::from("Streaming model via block DMA (Esc to cancel)"),
        });
        s.notify();
    }
    render_cranpose_frame(ui, hw_fb, show_cursor);

    kprintln!(
        "[llm] Streaming {} ({} MiB) -> arena {:#x}...",
        model.display_path(),
        model.size_bytes / (1024 * 1024),
        arena_phys
    );

    power::tick(true);
    let t_start = cpu::now_nanos();
    let mut last_pump_ns = 0u64;
    let mut last_ui_ns = t_start;
    input::clear_live_cancel();
    net::set_model_loading(true);
    let load_res = ext4::load_model_to_phys(&model, arena_phys, &mut |done, total| {
        let now = cpu::now_nanos();
        if now.saturating_sub(last_pump_ns) >= 4_000_000 || done == total {
            last_pump_ns = now;
            fb::pump_live_mid_inference();
            for _ in 0..4 {
                if !net::poll_nonblocking_progress() {
                    break;
                }
            }
            input::poll_serial();
            if input::take_live_cancel() {
                return Err("Model load cancelled");
            }
            let chat_focused = {
                let s = shared.borrow();
                s.desktop.is_visible(desktop::AppId::Chat)
                    && s.desktop.is_focused(desktop::AppId::Chat)
                    && s.desktop.active_input == desktop::InputTarget::ChatDraft
            };
            if chat_focused {
                for _ in 0..64 {
                    let Some(ev) = input::pop_if(|e| {
                        matches!(
                            e,
                            InputEvent::KeyDown {
                                key: KeyCode::Escape | KeyCode::Enter | KeyCode::Backspace,
                                ctrl: false,
                                alt: false,
                                ..
                            } | InputEvent::KeyDown {
                                key: KeyCode::Char(_),
                                ctrl: false,
                                alt: false,
                                ..
                            } | InputEvent::KeyUp {
                                key: KeyCode::Escape
                                    | KeyCode::Enter
                                    | KeyCode::Backspace
                                    | KeyCode::Char(_),
                            }
                        )
                    }) else {
                        break;
                    };
                    match ev {
                        InputEvent::KeyDown { key: KeyCode::Escape, .. } => {
                            return Err("Model load cancelled");
                        }
                        InputEvent::KeyDown { key: KeyCode::Enter, ctrl: false, alt: false, .. } => {
                            let mut s = shared.borrow_mut();
                            let draft = core::mem::take(&mut s.draft);
                            let trimmed = draft.trim();
                            if !trimmed.is_empty() {
                                match s.queued_prompt.enqueue(trimmed) {
                                    Ok(()) => {
                                        net::set_queued_prompt_pending(true);
                                        kprintln!(
                                            "[llm] Queued prompt during model load ({} bytes)",
                                            trimmed.len()
                                        );
                                        s.messages.push(ChatMessage {
                                            is_user: true,
                                            text: String::from(trimmed),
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
                                        s.draft = draft;
                                        kprintln!("[llm] Rejected extra queued prompt: {}", reason);
                                    }
                                }
                            }
                        }
                        InputEvent::KeyDown { key: KeyCode::Backspace, .. } => {
                            let mut s = shared.borrow_mut();
                            if s.draft.pop().is_some() {
                                s.notify();
                            }
                        }
                        InputEvent::KeyDown { key: KeyCode::Char(c), ctrl: false, alt: false, .. }
                            if !c.is_control() =>
                        {
                            let mut s = shared.borrow_mut();
                            if s.draft.len() < 4096 {
                                s.draft.push(c);
                                s.notify();
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        let now = cpu::now_nanos();
        if now.saturating_sub(last_ui_ns) >= 50_000_000 || done == total {
            last_ui_ns = now;
            let elapsed_ms = (now.saturating_sub(t_start) / 1_000_000).max(1);
            let mb_per_sec = (done.saturating_mul(1000)) / (elapsed_ms.saturating_mul(1024 * 1024));
            {
                let mut s = shared.borrow_mut();
                if let Some(lp) = s.loading_progress.as_mut() {
                    lp.done_bytes = done;
                    lp.total_bytes = total;
                    lp.mb_per_sec = mb_per_sec;
                }
                s.thermal_pill = power::format_header_pill();
                s.notify();
            }
            render_cranpose_frame(ui, hw_fb, show_cursor);
        }
        Ok(())
    });
    net::set_model_loading(false);

    if let Err(err) = load_res {
        mem::release_model_arena();
        let cancelled = err == "Model load cancelled";
        net::cancel_pending_api_prompt(err);
        net::set_queued_prompt_pending(false);
        net::record_boot_recovery(err, cancelled);
        kprintln!("[llm] Model stream stopped for {}: {}", model.path, err);
        let mut s = shared.borrow_mut();
        s.queued_prompt.cancel();
        s.load_error = Some(String::from(err));
        s.loading_progress = None;
        s.notify();
        return;
    }

    let load_ms = cpu::now_nanos().saturating_sub(t_start) / 1_000_000;
    {
        let mut s = shared.borrow_mut();
        if let Some(lp) = s.loading_progress.as_mut() {
            lp.done_bytes = model.size_bytes;
            lp.stage = String::from("Parsing GGUF weights and KV buffers...");
        }
        s.notify();
    }
    render_cranpose_frame(ui, hw_fb, show_cursor);

    match unsafe {
        LlmSession::load_from_phys_with_profile(arena_phys, model.size_bytes, max_seq_len, profile)
    } {
        Ok(sess) => {
            kprintln!(
                "[MODEL_LOADED] name='{}' size_mib={} load_ms={} parse_ms={}",
                sess.model_name(),
                sess.model_size_mib(),
                load_ms,
                sess.parse_ms
            );
            let queued = {
                let mut s = shared.borrow_mut();
                activate_session(&mut s, &sess, Some(idx), profile);
                if profile.open_chat {
                    show_chat(&mut s);
                }
                let prompt = s.queued_prompt.take_ready();
                net::set_queued_prompt_pending(false);
                prompt
            };
            *session = Some(sess);
            if let Some(prompt) = queued {
                let (max_tok, preserved_draft) = {
                    let mut s = shared.borrow_mut();
                    (s.max_gen_tokens, core::mem::take(&mut s.draft))
                };
                start_prompt(shared, session, prompt, false, false, max_tok);
                if !preserved_draft.is_empty() {
                    let mut s = shared.borrow_mut();
                    s.draft = preserved_draft;
                    s.notify();
                }
            }
        }
        Err(err) => {
            mem::release_model_arena();
            net::cancel_pending_api_prompt(err);
            net::set_queued_prompt_pending(false);
            net::record_boot_recovery(err, false);
            kprintln!("[llm] GGUF activation failed for {}: {}", model.path, err);
            let mut s = shared.borrow_mut();
            s.queued_prompt.cancel();
            s.load_error = Some(format!("GGUF activation failed: {}", err));
            s.loading_progress = None;
            s.notify();
        }
    }
}

fn finish_tool_http(conn_idx: usize, outcome: &tools::ToolOutcome) {
    let body = format!(
        "{{\"ok\":true,\"tool\":\"{}\",\"display\":\"{}\",\"result\":\"{}\"}}\n",
        tools::json_escape(&outcome.resolved_name),
        tools::json_escape(&outcome.display_line),
        tools::json_escape(&outcome.result_text)
    );
    net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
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
                    s.power_label = String::from(power::profile().label());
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
                    s.actions.push(UiAction::WinOpen(desktop::AppId::ComposeApp));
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
    let prompt_trimmed = prompt.trim().to_string();
    if prompt_trimmed.is_empty() {
        return;
    }

    let (thinking, tools_enabled) = {
        let mut s = shared.borrow_mut();
        if force_tools && s.sys.has_tools {
            s.tools_enabled = true;
        }
        s.draft.clear();
        s.messages.push(ChatMessage {
            is_user: true,
            text: prompt_trimmed.clone(),
            meta: String::new(),
        });
        if session.is_none() {
            if s.loading_progress.is_some() {
                if s.queued_prompt.enqueue(&prompt_trimmed).is_ok() {
                    net::set_queued_prompt_pending(true);
                }
                s.messages.push(ChatMessage {
                    is_user: false,
                    text: String::from(
                        "Prompt queued while model is loading (press Esc to cancel load).",
                    ),
                    meta: String::from("queued"),
                });
            } else {
                s.messages.push(ChatMessage {
                    is_user: false,
                    text: String::from(
                        "No model is currently loaded. Click Models (F7) to pick a GGUF file from SSD.",
                    ),
                    meta: String::from("offline"),
                });
            }
            s.request_scroll_to_bottom(true);
            s.notify();
            return;
        }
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
        let history: Vec<(bool, String)> = {
            let s = shared.borrow();
            let end = s.messages.len().saturating_sub(1);
            let start = end.saturating_sub(16);
            s.messages[start..end]
                .iter()
                .map(|m| (m.is_user, m.text.clone()))
                .collect()
        };
        let turn_refs: Vec<(bool, &str)> = history.iter().map(|(u, t)| (*u, t.as_str())).collect();
        kprintln!("[chat] User: {}", prompt_trimmed);
        sess.start_chat(&turn_refs, thinking, tools_enabled, greedy, max_tokens);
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
    if app.prefer_gpu && !power::snapshot().is_hypervisor && nvgpu::has_supported_gpu()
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
                    kprintln!("[app] GPU host unavailable for {} ({}); using CPU", app.name, err);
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
    kprintln!("[CRANOS_READY] boot={}ms app={}", cpu::now_nanos() / 1_000_000, app.name);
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
                ExternalHost::Gpu(_) => hw_fb.draw_cursor_direct(cursor_x as u32, cursor_y as u32, false),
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
    kprintln!("  CranOS v0.22 — Bare-Metal Desktop, RTX 2070 LLM+UI & Kiwix");
    kprintln!("======================================================");

    let boot_info = unsafe { &*(boot_info_ptr as *const BootInfo) };
    if boot_info.magic != BOOT_INFO_MAGIC {
        kprintln!("FATAL: invalid BootInfo magic: {:#x}", boot_info.magic);
        loop {
            unsafe { asm!("cli; hlt") };
        }
    }

    // Old loaders only provide the BootInfo prefix. The V2 entry tag
    // explicitly grants access to the initialized tail in the same page.
    let extended = has_update.then(|| unsafe {
        &*(boot_info_ptr as *const cranos_boot_info::slots::BootInfoV2)
    });
    let update = extended.map(|b| b.update);
    boot_slots::init(boot_info.active_slot, boot_info.watchdog_secs, extended);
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
        let msg = format!("CRANOS RUST PANIC\n{}", info);
        kprintln!("\n=== {} ===", msg);
        crash_log::record(&msg);
        fb::diag_panic_banner(&msg);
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
    let pending_smp = smp::begin_init(boot_info.acpi_rsdp_addr, boot_info.pml4_phys_addr);
    power::init();
    trace.mark("smp_init");
    fb::diag_strip(4, 0x0038_BDF8, 6);

    ps2::init();
    trace.mark("ps2");
    i2c_hid::init(boot_info.pml4_phys_addr);
    trace.mark("i2c");
    let (devices, pci_buses) = pci::discover(roots);
    trace.mark("pci");
    let nvme_disks = nvme::init(boot_info.pml4_phys_addr, devices);
    trace.mark("nvme");
    ring0::init(boot_info.pml4_phys_addr);
    let is_trial_boot = update.is_some_and(|u| u.trial_boot != 0);
    hw_watchdog::init(boot_info.watchdog_secs, trial_watchdog_secs, is_trial_boot);
    let esp_vols = fat32::init();
    // Read one byte beyond the expected value. An invalid or truncated
    // diagnostic request must not start benchmarks on an ordinary boot.
    let diagnostics = esp_vols > 0
        && matches!(fat32::read_file("/esp/EFI/cranos/SELFTEST", 3).as_deref(), Ok(b"1\n"));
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
        live_window::restore_catalog();
    }
    trace.mark("catalog");
    // The ESP and its application manifests use NVMe directly. Only a
    // configured boot, an external app or diagnostics need other devices
    // before the first desktop pass. Apply a requested air gap immediately.
    let model_cfg = fat32::read_file("/esp/EFI/cranos/MODEL.CFG", 1025).ok();
    let scan_models_at_boot = diagnostics || model_cfg.is_some();
    let mut startup = startup::Startup::new(scan_models_at_boot);
    if diagnostics
        || external_app.is_some()
        || boot_info.model_size != 0
        || model_cfg.is_some()
        || boot_info.airgap_mode != 0
    {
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
    let mut defer_zims = !diagnostics;
    let discovered_zims = if defer_zims || startup.pending() {
        Vec::new()
    } else {
        zim::discover(false)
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
        let grep_ok = ext4::grep_dir("/home/s", "utf8-test", 4)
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
            kprintln!("[selftest] Rescue+Forensics verified (SMART+ErrLog+MCA+PCIe+SMBIOS+ACPI+grep)");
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

    // The session decides GPU attachment at construction time.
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
        gop_res: format!("{}x{}", boot_info.fb.width, boot_info.fb.height),
        input_summary: startup.input_summary(),
        storage_summary: startup.storage_summary(nvme_disks, esp_vols),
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
    sync_cover(&mut cover, &mut ui, &hw_fb, ui_scale, &ui_fonts, idle.is_dark());
    repaint_full_cranpose(cover.as_mut().map_or(&mut ui, lock_screen::Cover::host), &mut hw_fb, cursor_moved);
    trace.mark("frame");
    if power::snapshot().is_hypervisor {
        kprintln!("[cranpose-host] desktop {}", ui.debug_summary());
    }
    let desktop_ms = cpu::now_nanos() / 1_000_000;
    net::record_desktop_interactive(desktop_ms);
    kprintln!("[DESKTOP_FRAME] boot_ms={}", desktop_ms);
    // Only configured boot models initialize bare-metal RTX GSP firmware during
    // startup; manual desktop boots keep AVX2 WC present live immediately and
    // automatically activate the RTX GPU on demand when loading a model,
    // launching a Venus/VR container, or opening the GPU demo.
    let mut start_gpu = !power::snapshot().is_hypervisor
        && nvgpu::has_supported_gpu()
        && !nvgpu::is_ready()
        && model_cfg.is_some();
    if !start_gpu {
        let mut s = shared.borrow_mut();
        s.gpu_status = effective_gpu_status(nvgpu::is_ready(), gpu_bridge::desktop_status());
    }
    if !startup.pending() && start_gpu {
        init_gpu_and_update_ui(&shared, &mut ui, &mut hw_fb, cursor_moved, false);
        trace.mark("gpu");
        start_gpu = false;
    }
    use cranos_runtime::boot_profile::BootModelPlan;
    let load_ctx = nvgpu_qwen4::effective_max_seq_len(max_seq_len);
    let boot_error = match selection {
        Ok(BootModelPlan::Manual) => None,
        Ok(BootModelPlan::Preloaded(profile)) => {
            if profile.backend != cranos_runtime::boot_profile::PreferredBackend::Cpu {
                let _ = ensure_gpu_compute_for_llm(&shared, &mut ui, &mut hw_fb, cursor_moved);
            }
            kprintln!("[llm] Parsing preloaded GGUF '{}'", boot_info.model_name_str());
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
                    None
                }
                Err(err) => Some(format!("Preloaded GGUF failed: {}", err)),
            }
        }
        Ok(BootModelPlan::Discovered { index, profile }) => {
            load_discovered_model(index, load_ctx, profile, &shared, &mut session, &mut ui, &mut hw_fb, cursor_moved);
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
    }
    if defer_zims {
        repaint_full_cranpose(&mut ui, &mut hw_fb, cursor_moved);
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
    let mut last_net_check_ns = cpu::now_nanos();
    let mut watchdog_activity_ns = cpu::now_nanos();
    // The panel of a restart on the screen.
    let mut end_panels = Vec::new();
    let mut last_ram_rev = cranscript::ram_files_rev();
    let mut last_wifi_rev = wifi::ui_revision();
    let mut last_windows_launch_rev = win_agent_host::pending_launch_revision();
    let mut last_temp_disk_rev = svm_uefi::temp_disk_revision();
    let mut check_windows_notices = true;
    let mut last_net_rev = net::interfaces_revision();
    buttons::init();
    let mut brightness_key = None;
    let mut last_host_diag = if power::snapshot().is_hypervisor {
        ui.debug_summary()
    } else {
        String::new()
    };
    struct ActiveApiStream {
        conn_idx: usize,
        req_id: String,
        req_seq: u64,
        created: u64,
        model: String,
        stream: bool,
        include_usage: bool,
        external_tools: bool,
        stop: Vec<String>,
        prompt_tokens: usize,
        cached_tokens: usize,
        raw_text: String,
        emitted_bytes: usize,
        tool_calls: Vec<openai::EmittedToolCall>,
        sent_tc_count: usize,
    }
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
            input_triggered_render |= boot_autostart.poll(&shared, &mut ui);
        }
        if deferred.is_none() {
            vr_host::poll();
            svm_uefi::poll();
            gpu_bridge::present_drm_displays_if_active(cpu::now_nanos());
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
                s.desktop.show_toast(msg, cpu::now_nanos());
                s.notify();
            } else if app_installer::poll_progress_ui_tick(cpu::now_nanos()) {
                shared.borrow_mut().notify();
            }
            net_tasks.poll(&shared);
        }

        if defer_zims && deferred.is_none() && shared.borrow().desktop.is_visible(desktop::AppId::Kiwix) {
            defer_zims = false;
            let list = zim::discover(false);
            let mut s = shared.borrow_mut();
            s.kiwix.status = format!("Found {}", ui_kit::counted(list.len(), "archive", "archives"));
            s.kiwix.catalog = list;
            s.notify();
        }

        // Reap completions before every client gets its turn. In particular,
        // a later client must not consume the wakeup for an earlier one just
        // before idle. ready_before_idle checks any new transfers below.
        cpu::poll_rate();
        nvme::background::poll();
        guest_volume::poll_closing();
        toolchain::poll();

        // Poll once per pass. Guest state lives in the job, independently of
        // the HTTP connection, model, chat history or foreground window.
        // Wait for deferred device discovery (SATA, USB xHCI, volumes, audio,
        // network) before running restored driver boot probes or services.
        let drivers_busy = if deferred.is_none() {
            driver_host::poll() | dev_loop::poll()
        } else {
            false
        };
        let guest_busy = tools::poll_guest() | worker::poll_worker() | drivers_busy | files_ui::poll(&shared);
        if deferred.is_none() && !input_triggered_render {
            // Prefetch persisted app snapshots into RAM in the background without locking the
            // physical RTX GPU into Venus mode (leaving it free for automatic LLM GPU compute
            // or on-demand Venus launch).
            let _ = vm_snapshot_store::step_prefetch();
            if program_icons::step() {
                shared.borrow_mut().notify();
            }
        }
        // The copies of closed programs go to the disk in short steps.
        let saving = vm_snapshot_host::step();
        if vm_snapshot_store::create::take_ui_changed()
            && shared.borrow().desktop.is_visible(desktop::AppId::Triage)
        {
            shared.borrow_mut().notify();
        }
        if terminal_build.as_ref().is_some_and(tools::is_build_complete)
            && let Some((inv, outcome)) = terminal_build.take().and_then(tools::take_completed_build)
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
            finish_tool_http(conn_idx, &outcome);
        }

        // Dispatch deferred bare-metal HTTP rescue/tool/script/PCAP/model actions safely outside NET_STATE borrow
        while let Some(http_act) = net::take_pending_http_action() {
            watchdog_activity_ns = cpu::now_nanos();
            match http_act {
                net::PendingHttpAction::Triage { conn_idx } => {
                    let report = forensics::triage_report();
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "text/plain; charset=utf-8",
                        report.as_bytes(),
                    );
                }
                net::PendingHttpAction::Bundle { conn_idx } => {
                    let bundle = forensics::bundle_json();
                    net::finish_http_response_extra(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        "Content-Disposition: attachment; filename=\"cranos-bundle.json\"\r\n",
                        bundle.as_bytes(),
                    );
                }
                net::PendingHttpAction::Pcap { conn_idx, duration_ms } => match net::capture_pcap(duration_ms) {
                    Ok((pcap, count)) => {
                        let extra = format!(
                            "Content-Disposition: attachment; filename=\"cranos.pcap\"\r\nX-Pcap-Packets: {}\r\n",
                            count
                        );
                        net::finish_http_response_extra(
                            conn_idx,
                            "200 OK",
                            "application/vnd.tcpdump.pcap",
                            &extra,
                            &pcap,
                        );
                    }
                    Err(e) => {
                        let body = format!("{{\"error\":\"{}\"}}\n", e);
                        net::finish_http_response(conn_idx, "500 Internal Server Error", "application/json", body.as_bytes());
                    }
                },
                net::PendingHttpAction::Tool { conn_idx, name, payload, as_llm } => {
                    let caller = if as_llm {
                        cranos_runtime::dev_loop::DevCaller::Llm
                    } else {
                        cranos_runtime::dev_loop::DevCaller::User
                    };
                    let loopcd_label = shared.borrow().loopcd_label;
                    let (model_name, model_size_mib, kv_pos, is_looped, prefill_cores, decode_cores) =
                        match session.as_ref() {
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
                    let mut outcome = tools::execute_tool(&name, &payload, &ctx);
                    if let Some(mut ticket) = outcome.wait_for_build.take() {
                        ticket.attach_invocation(invocation);
                        net::await_build(conn_idx, ticket);
                        continue;
                    }
                    let _ = tools::commit_outcome(invocation, &outcome);
                    finish_tool_http(conn_idx, &outcome);
                }
                net::PendingHttpAction::Script { conn_idx, code, arg } => {
                    match cranscript::run_script(&code, arg.as_deref()) {
                        Ok(r) => {
                            let body = format!(
                                "{{\"ok\":true,\"return\":\"{}\",\"output\":\"{}\",\"steps\":{},\"elapsed_us\":{},\"drew_canvas\":{}}}\n",
                                tools::json_escape(&r.return_val),
                                tools::json_escape(&r.output),
                                r.steps,
                                r.elapsed_us,
                                r.drew_canvas
                            );
                            net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                        }
                        Err(e) => {
                            let body = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&e.message)
                            );
                            net::finish_http_response(conn_idx, "400 Bad Request", "application/json", body.as_bytes());
                        }
                    }
                }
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
                    net::finish_http_response(conn_idx, status, "application/json", body.as_bytes());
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
                                let body = format!("{{\"ok\":false,\"error\":\"{}\"}}\n", tools::json_escape(err));
                                net::finish_http_response(conn_idx, "400 Bad Request", "application/json", body.as_bytes());
                                continue;
                            }
                        }
                    }
                    if let Some(f) = fallback.as_deref() {
                        match cranos_runtime::boot_profile::FallbackPolicy::parse(f) {
                            Ok(parsed) => profile.fallback = parsed,
                            Err(err) => {
                                let body = format!("{{\"ok\":false,\"error\":\"{}\"}}\n", tools::json_escape(err));
                                net::finish_http_response(conn_idx, "400 Bad Request", "application/json", body.as_bytes());
                                continue;
                            }
                        }
                    }
                    if let Some(sess) = session.as_mut()
                        && sess.is_busy()
                    {
                        sess.stop();
                    }
                    if !shared.borrow().models_scanned {
                        let refreshed = ext4::discover_models();
                        let mut s = shared.borrow_mut();
                        s.discovered_models = refreshed;
                        s.models_scanned = true;
                        s.notify();
                    }
                    let chosen_idx = {
                        let s = shared.borrow();
                        if let Ok(idx) = selector.trim().parse::<usize>()
                            && idx < s.discovered_models.len()
                        {
                            Some(idx)
                        } else {
                            let needle = selector.trim().to_ascii_lowercase();
                            s.discovered_models.iter().position(|m| {
                                m.title.to_ascii_lowercase().contains(&needle)
                                    || m.filename.to_ascii_lowercase().contains(&needle)
                                    || m.path.to_ascii_lowercase().contains(&needle)
                            })
                        }
                    };
                    if let Some(idx) = chosen_idx {
                        if profile.backend != cranos_runtime::boot_profile::PreferredBackend::Cpu {
                            let _ = ensure_gpu_compute_for_llm(&shared, &mut ui, &mut hw_fb, cursor_moved);
                        }
                        let load_ctx = nvgpu_qwen4::effective_max_seq_len(max_seq_len);
                        load_discovered_model(
                            idx,
                            load_ctx,
                            profile,
                            &shared,
                            &mut session,
                            &mut ui,
                            &mut hw_fb,
                            cursor_moved,
                        );
                        if let Some(sess) = session.as_ref() {
                            let body = format!(
                                "{{\"ok\":true,\"index\":{},\"model\":\"{}\",\"size_mib\":{},\"parse_ms\":{},\"inference\":{}}}\n",
                                idx,
                                tools::json_escape(sess.model_name()),
                                sess.model_size_mib(),
                                sess.parse_ms,
                                net::inference_json(Some(sess.inference()))
                            );
                            net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                        } else {
                            let err = shared
                                .borrow()
                                .load_error
                                .clone()
                                .unwrap_or_else(|| String::from("model load failed"));
                            let body = format!("{{\"ok\":false,\"error\":\"{}\"}}\n", tools::json_escape(&err));
                            net::finish_http_response(conn_idx, "500 Internal Server Error", "application/json", body.as_bytes());
                        }
                    } else {
                        let body = format!(
                            "{{\"ok\":false,\"error\":\"no model matched '{}'\"}}\n",
                            tools::json_escape(&selector)
                        );
                        net::finish_http_response(conn_idx, "404 Not Found", "application/json", body.as_bytes());
                    }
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
                                    let body = format!(
                                        "{{\"ok\":true,\"active\":true,\"gpu\":{},\"tab\":\"{}\"}}\n",
                                        is_gpu, t_label
                                    );
                                    net::finish_http_response(
                                        conn_idx,
                                        "200 OK",
                                        "application/json",
                                        body.as_bytes(),
                                    );
                                }
                                Err(err) => {
                                    let body = format!(
                                        "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                        err.replace('"', "'")
                                    );
                                    net::finish_http_response(
                                        conn_idx,
                                        "500 Internal Server Error",
                                        "application/json",
                                        body.as_bytes(),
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
                            let body = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&err)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "502 Bad Gateway",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::UnloadModel { conn_idx } => {
                    if session.is_some() {
                        session = None;
                        mem::release_model_arena();
                        vram_arbiter::set_llm_loaded(false);
                        net::set_active_model(None);
                        net::record_model_unloaded();
                        kprintln!("[llm] Remote HTTP unloaded active model and released Model Arena");
                    }
                    if nvgpu::is_ready() {
                        let _ = nvgpu::unload_gsp();
                    }
                    {
                        let mut s = shared.borrow_mut();
                        apply_session_summary(&mut s.sys, None);
                        s.active_model_idx = None;
                        s.gpu_ready = nvgpu::is_ready();
                        s.gpu_status = effective_gpu_status(s.gpu_ready, gpu_bridge::desktop_status());
                        s.messages.clear();
                        s.draft.clear();
                        s.perf = PerfMetrics::default();
                        s.phase = SessionPhase::Idle;
                        s.desktop.open_or_focus(desktop::AppId::Models);
                        s.notify();
                    }
                    net::finish_http_response(conn_idx, "200 OK", "application/json", b"{\"ok\":true,\"unloaded\":true}\n");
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
                    let (status, body) = match search_index::build_index(&path, max_files, max_mb) {
                        Ok(st) => ("200 OK", search_index::format_stats_json(&st)),
                        Err(e) => (
                            "400 Bad Request",
                            format!("{{\"ok\":false,\"error\":\"{}\"}}\n", openai::json_escape_strict(&e)),
                        ),
                    };
                    net::finish_http_response(conn_idx, status, "application/json", body.as_bytes());
                }
                net::PendingHttpAction::ZimList { conn_idx, rescan } => {
                    let list = zim::discover(rescan);
                    let body = zim::format_catalog_json(&list);
                    net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                }
                net::PendingHttpAction::ZimSearch {
                    conn_idx,
                    query,
                    archive,
                    mode,
                    limit,
                } => {
                    let mode_s = mode.as_deref().unwrap_or("auto");
                    let (status, body) =
                        match zim::search(&query, archive.as_deref(), mode.as_deref(), limit) {
                            Ok((hits, arch_used, us)) => (
                                "200 OK",
                                zim::format_hits_json(&query, &arch_used, mode_s, us, &hits),
                            ),
                            Err(e) => (
                                "400 Bad Request",
                                format!(
                                    "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                    openai::json_escape_strict(&e)
                                ),
                            ),
                        };
                    net::finish_http_response(conn_idx, status, "application/json", body.as_bytes());
                }
                net::PendingHttpAction::ZimRead {
                    conn_idx,
                    archive,
                    path,
                    max_chars,
                    offset,
                    raw,
                } => match zim::read_article(&archive, &path, max_chars, offset, raw) {
                    Ok((art, us)) if raw => {
                        net::finish_http_response(conn_idx, "200 OK", &art.mime, &art.raw_bytes);
                        let _ = us;
                    }
                    Ok((art, us)) => {
                        let body = zim::format_article_json(&art, us);
                        net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            body.as_bytes(),
                        );
                    }
                    Err(e) => {
                        let body = format!(
                            "{{\"ok\":false,\"error\":\"{}\"}}\n",
                            openai::json_escape_strict(&e)
                        );
                        net::finish_http_response(
                            conn_idx,
                            "404 Not Found",
                            "application/json",
                            body.as_bytes(),
                        );
                    }
                },
                net::PendingHttpAction::Desktop { conn_idx, payload } => {
                    if !payload.trim().is_empty() {
                        let act = tools::extract_json_str(&payload, "action")
                            .unwrap_or_default()
                            .to_ascii_lowercase();
                        let app_opt = tools::extract_json_str(&payload, "app")
                            .and_then(|a| desktop::AppId::parse(&a));
                        let surface = tools::extract_json_u64(&payload, "surface_id").unwrap_or(0);
                        if app_opt == Some(desktop::AppId::Guest)
                            // Only a focus request may name a guest behind the current one.
                            && !(act == "focus" && live_window::focus_session(surface))
                            && surface != live_window::surface()
                            && surface != live_window::common_surface()
                        {
                            net::finish_http_response(conn_idx, "409 Conflict", "application/json",
                                br#"{"error":"missing or expired surface_id"}"#);
                            continue;
                        }
                        match act.as_str() {
                            "open" | "focus" => {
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
                                        s.desktop.set_rect(id, x as f32, y as f32, w as f32, h as f32);
                                    }
                                    s.notify();
                                }
                            }
                            "close" | "quit" => {
                                if let Some(id) = app_opt {
                                    let close = if act == "quit" { live_window::quit } else { live_window::close };
                                    let mut s = shared.borrow_mut();
                                    if id == desktop::AppId::Guest && surface != 0 {
                                        live_window::close_and_show_next(surface, close);
                                    } else {
                                        s.desktop.close(id);
                                    }
                                    s.notify();
                                }
                            }
                            "minimize" => {
                                if let Some(id) = app_opt {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.minimize(id);
                                    s.notify();
                                }
                            }
                            "maximize" => {
                                if let Some(id) = app_opt {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.toggle_maximize(id);
                                    s.notify();
                                }
                            }
                            "minimize_all" => {
                                let mut s = shared.borrow_mut();
                                live_window::minimize_v2_windows(None);
                                s.desktop.minimize_all();
                                s.notify();
                            }
                            "tile" => {
                                let mut s = shared.borrow_mut();
                                s.desktop.set_layout(desktop::LayoutMode::Tiled);
                                s.notify();
                            }
                            "float" => {
                                let mut s = shared.borrow_mut();
                                s.desktop.set_layout(desktop::LayoutMode::Floating);
                                s.notify();
                            }
                            "snap" => {
                                if let Some(id) = app_opt
                                    && let Some(zone) = tools::extract_json_str(&payload, "zone")
                                        .and_then(|z| desktop::SnapZone::parse(&z))
                                {
                                    let mut s = shared.borrow_mut();
                                    s.desktop.snap_window(id, zone);
                                    s.desktop.show_toast(
                                        format!("{}: {}", id.name(), zone.label()),
                                        cpu::now_nanos(),
                                    );
                                    s.notify();
                                }
                            }
                            "workspace" => {
                                if let Some(id) = tools::extract_json_u64(&payload, "id") {
                                    let ws = id.saturating_sub(1).min(1) as u8;
                                    let mut s = shared.borrow_mut();
                                    s.desktop.switch_workspace(ws);
                                    s.notify();
                                }
                            }
                            "move_ws" => {
                                if let (Some(id), Some(ws_num)) = (
                                    app_opt,
                                    tools::extract_json_u64(&payload, "id"),
                                ) {
                                    let ws = ws_num.saturating_sub(1).min(1) as u8;
                                    let mut s = shared.borrow_mut();
                                    s.desktop.move_to_workspace(id, ws);
                                    s.notify();
                                }
                            }
                            "context_menu" => {
                                let x = tools::extract_json_u64(&payload, "x").unwrap_or(180) as f32;
                                let y = tools::extract_json_u64(&payload, "y").unwrap_or(140) as f32;
                                let mut s = shared.borrow_mut();
                                s.desktop.open_context_menu(x, y);
                                s.notify();
                            }
                            "launcher" => {
                                let mut s = shared.borrow_mut();
                                s.desktop.toggle_launcher();
                                s.notify();
                            }
                            "power_menu" => {
                                let mut s = shared.borrow_mut();
                                let next = !s.desktop.power_menu_open;
                                s.desktop.close_popovers();
                                s.desktop.power_menu_open = next;
                                s.notify();
                            }
                            "kiwix_search" => {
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
                            }
                            "kiwix_open" => {
                                let arch = tools::extract_json_str(&payload, "archive").unwrap_or_default();
                                let path = tools::extract_json_str(&payload, "path").unwrap_or_default();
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
                            }
                            "terminal" => {
                                let cmd = tools::extract_json_str(&payload, "cmd").unwrap_or_default();
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Terminal);
                                s.actions.push(UiAction::TerminalExec(cmd));
                                s.notify();
                            }
                            "files_cd" => {
                                let path = tools::extract_json_str(&payload, "path").unwrap_or_else(|| String::from("vol0:/"));
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Files);
                                s.actions.push(UiAction::FilesNavigate(path));
                                s.notify();
                            }
                            "files_change" => {
                                let (status, body) = match file_ops::api(&payload) {
                                    Ok(body) => ("200 OK", body),
                                    Err(why) => ("400 Bad Request", serde_json::json!({ "ok": false, "error": why })),
                                };
                                net::finish_http_response(conn_idx, status, "application/json", format!("{body}\n").as_bytes());
                                continue;
                            }
                            "editor_open" => {
                                let name = tools::extract_json_str(&payload, "name")
                                    .unwrap_or_else(|| String::from("scratch.cs"));
                                let code = tools::extract_json_str(&payload, "code").unwrap_or_default();
                                let is_asm = payload.contains("\"asm\":true")
                                    || payload.contains("\"asm\": true")
                                    || name.ends_with(".asm")
                                    || name.ends_with(".s");
                                let mut s = shared.borrow_mut();
                                s.actions.push(UiAction::OpenSnippetInEditor { name, code, is_asm });
                                s.notify();
                            }
                            "editor_save" => {
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Editor);
                                s.actions.push(UiAction::EditorSave);
                                s.notify();
                            }
                            "editor_run" => {
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Editor);
                                s.actions.push(UiAction::EditorRun);
                                s.notify();
                            }
                            "system_tab" => {
                                let tab = match tools::extract_json_str(&payload, "tab")
                                    .unwrap_or_default()
                                    .to_ascii_lowercase()
                                    .as_str()
                                {
                                    "general" => system_ui::SystemTab::General,
                                    "appearance" => system_ui::SystemTab::Appearance,
                                    "apps" => system_ui::SystemTab::Apps,
                                    "keyboard" => system_ui::SystemTab::Keyboard,
                                    "shortcuts" => system_ui::SystemTab::Shortcuts,
                                    "installer" => system_ui::SystemTab::Installer,
                                    "audio" | "sound" => system_ui::SystemTab::Audio,
                                    "network" | "wifi" => system_ui::SystemTab::Network,
                                    "vr" | "display" | "displays" => system_ui::SystemTab::Displays,
                                    "triage" | "hardware" => system_ui::SystemTab::Triage,
                                    _ => system_ui::SystemTab::Storage,
                                };
                                let input_opt = tools::extract_json_str(&payload, "input")
                                    .map(|s| s.to_ascii_lowercase());
                                let (disp_out, virt_disp) = if tab == system_ui::SystemTab::Displays {
                                    (
                                        gpu_bridge::display_outputs_snapshot().map(Rc::new),
                                        Rc::new(vr_host::virtual_displays_summary()),
                                    )
                                } else {
                                    (None, Rc::new(Vec::new()))
                                };
                                let mut s = shared.borrow_mut();
                                s.desktop.open_or_focus(desktop::AppId::Triage);
                                s.system_tab = tab;
                                if tab == system_ui::SystemTab::Triage && s.triage_report.is_empty() {
                                    s.actions.push(ui::UiAction::RefreshTriage);
                                }
                                if tab == system_ui::SystemTab::Displays {
                                    s.display_outputs = disp_out;
                                    s.virtual_displays = virt_disp;
                                }
                                if tab == system_ui::SystemTab::Network {
                                    match input_opt.as_deref() {
                                        Some("wifi_ssid") => {
                                            s.desktop.active_input =
                                                desktop::InputTarget::WifiSsid;
                                        }
                                        Some("wifi_passphrase") => {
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
                            }
                            "rtx_aurora" => {
                                let frame = tools::extract_json_u64(&payload, "frame").unwrap_or(24) as u32;
                                let _ = nvgpu_ui::render_aurora_frame(frame, true);
                                let body = desktop::format_desktop_state_json(&shared.borrow());
                                net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                                continue;
                            }
                            "repaint" => {
                                repaint_full_cranpose(&mut ui, &mut hw_fb, false);
                                let body = desktop::format_desktop_state_json(&shared.borrow());
                                net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                                continue;
                            }
                            _ => {}
                        }
                        input_triggered_render = true;
                    }
                    let body = desktop::format_desktop_state_json(&shared.borrow());
                    net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                }
                net::PendingHttpAction::DesktopControls { conn_idx } => {
                    // List what is on the screen, not what the last request changed.
                    let ui = cover.as_mut().map_or(&mut ui, lock_screen::Cover::host);
                    render_cranpose_frame(ui, &mut hw_fb, cursor_moved);
                    let body = controls_json(&ui.controls());
                    net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                }
                net::PendingHttpAction::VrPairApprove { conn_idx, code } => {
                    match vr_host::approve_pending_pairing(code) {
                        Ok(msg) => {
                            let body = format!(
                                "{{\"ok\":true,\"message\":\"{}\"}}\n",
                                tools::json_escape(&msg)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                        Err(err) => {
                            let body = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&err)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "400 Bad Request",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::VrPairDeny { conn_idx } => {
                    match vr_host::deny_pending_pairing() {
                        Ok(msg) => {
                            let body = format!(
                                "{{\"ok\":true,\"message\":\"{}\"}}\n",
                                tools::json_escape(&msg)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                        Err(err) => {
                            let body = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&err)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "400 Bad Request",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::VrSetStream { conn_idx, payload } => {
                    match vr_host::update_stream_config(&payload) {
                        Ok(json_body) => {
                            let body = format!("{json_body}\n");
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                        Err(err) => {
                            let body = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&err)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "400 Bad Request",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::VrMenu { conn_idx } => {
                    let body = format!("{}\n", vr_host::menu_json());
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        body.as_bytes(),
                    );
                }
                net::PendingHttpAction::VrMenuRequest { conn_idx, payload } => {
                    match vr_host::apply_menu_request_json(&payload) {
                        Ok(json_body) => {
                            let menu = Rc::new(vr_host::local_menu_snapshot());
                            let mut s = shared.borrow_mut();
                            s.vr_menu = menu;
                            s.notify();
                            drop(s);
                            let body = format!("{json_body}\n");
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                        Err(err) => {
                            let body = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&err)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "400 Bad Request",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::VmSnapshotCapture { conn_idx, payload } => {
                    let parsed = serde_json::from_str::<serde_json::Value>(&payload).ok();
                    let name = parsed
                        .as_ref()
                        .and_then(|v| v.get("name").and_then(|x| x.as_str()))
                        .filter(|s| !s.is_empty())
                        .unwrap_or("linux-snap");
                    let kernel_path = parsed
                        .as_ref()
                        .and_then(|v| v.get("kernel").and_then(|x| x.as_str()));
                    let initrd_path = parsed
                        .as_ref()
                        .and_then(|v| v.get("initrd").and_then(|x| x.as_str()));
                    let blk_ro_path = parsed
                        .as_ref()
                        .and_then(|v| v.get("blk_ro").and_then(|x| x.as_str()));
                    let mem_mib = parsed
                        .as_ref()
                        .and_then(|v| v.get("mem_mib").and_then(|x| x.as_u64()))
                        .unwrap_or(256) as usize;
                    let timeout_ms = parsed
                        .as_ref()
                        .and_then(|v| v.get("timeout_ms").and_then(|x| x.as_u64()))
                        .unwrap_or(60_000);
                    let reply = match cranos_runtime::drive(
                        svm::capture_linux_snapshot_http(
                            name,
                            kernel_path,
                            initrd_path,
                            blk_ro_path,
                            mem_mib,
                            timeout_ms,
                        ),
                        || {
                            net::poll();
                            Ok(())
                        },
                    ) {
                        Ok(json) => json,
                        Err(err) => format!("{{\"ok\":false,\"error\":{:?}}}\n", err),
                    };
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        reply.as_bytes(),
                    );
                }
                net::PendingHttpAction::VmSnapshotRestore { conn_idx, payload } => {
                    let parsed = serde_json::from_str::<serde_json::Value>(&payload).ok();
                    let name = parsed
                        .as_ref()
                        .and_then(|v| v.get("name").and_then(|x| x.as_str()))
                        .filter(|s| !s.is_empty())
                        .unwrap_or("linux-snap");
                    let open_url = parsed
                        .as_ref()
                        .and_then(|v| v.get("open_url").and_then(|x| x.as_str()))
                        .unwrap_or("");
                    let open_file = parsed
                        .as_ref()
                        .and_then(|v| v.get("open_file").and_then(|x| x.as_str()))
                        .unwrap_or("");
                    let blk_ro_path = parsed
                        .as_ref()
                        .and_then(|v| v.get("blk_ro").and_then(|x| x.as_str()));
                    let disk_roundtrip = parsed
                        .as_ref()
                        .and_then(|v| v.get("disk_roundtrip").and_then(|x| x.as_bool()))
                        .unwrap_or(false);
                    let timeout_ms = parsed
                        .as_ref()
                        .and_then(|v| v.get("timeout_ms").and_then(|x| x.as_u64()))
                        .unwrap_or(30_000);
                    let reply = match cranos_runtime::drive(
                        svm::restore_linux_snapshot_http(
                            name,
                            open_url,
                            open_file,
                            blk_ro_path,
                            disk_roundtrip,
                            timeout_ms,
                        ),
                        || {
                            net::poll();
                            Ok(())
                        },
                    ) {
                        Ok(json) => json,
                        Err(err) => format!("{{\"ok\":false,\"error\":{:?}}}\n", err),
                    };
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        reply.as_bytes(),
                    );
                }
                net::PendingHttpAction::VmUefiBoot { conn_idx, payload } => {
                    let parsed = serde_json::from_str::<serde_json::Value>(&payload).ok();
                    let firmware = parsed
                        .as_ref()
                        .and_then(|v| v.get("firmware").and_then(|x| x.as_str()))
                        .map(String::from);
                    let disk = parsed
                        .as_ref()
                        .and_then(|v| v.get("disk").and_then(|x| x.as_str()))
                        .map(String::from);
                    let mem_mib = parsed
                        .as_ref()
                        .and_then(|v| v.get("mem_mib").and_then(|x| x.as_u64()))
                        .unwrap_or(1024) as usize;
                    let max_ms = parsed
                        .as_ref()
                        .and_then(|v| v.get("max_ms").and_then(|x| x.as_u64()))
                        .unwrap_or(15_000);
                    let open_window = parsed
                        .as_ref()
                        .and_then(|v| v.get("window").and_then(|x| x.as_bool()))
                        .unwrap_or(true);
                    let background = parsed
                        .as_ref()
                        .and_then(|v| v.get("background").and_then(|x| x.as_bool()))
                        .unwrap_or(false);
                    let title = parsed
                        .as_ref()
                        .and_then(|v| v.get("title").and_then(|x| x.as_str()))
                        .map(String::from);
                    let agent_mode = parsed
                        .as_ref()
                        .and_then(|v| v.get("agent").and_then(|x| x.as_bool()))
                        .unwrap_or(false);
                    let cfg = svm_uefi::UefiVmLaunchConfig {
                        firmware_path: firmware,
                        disk_spec: disk,
                        mem_mib,
                        max_ms,
                        open_window,
                        title,
                        agent_mode,
                        backing_override: None,
                        container_label: None,
                    };
                    let reply = if background {
                        match svm_uefi::spawn_background(cfg) {
                            Ok(json) => json,
                            Err(err) => format!("{{\"ok\":false,\"error\":{:?}}}\n", err),
                        }
                    } else {
                        match cranos_runtime::drive(
                            Box::pin(svm_uefi::boot_uefi_vm_http(cfg)),
                            || {
                                net::poll();
                                Ok(())
                            },
                        ) {
                            Ok(json) => json,
                            Err(err) => format!("{{\"ok\":false,\"error\":{:?}}}\n", err),
                        }
                    };
                    net::finish_http_response(
                        conn_idx,
                        "200 OK",
                        "application/json",
                        reply.as_bytes(),
                    );
                }
                net::PendingHttpAction::SystemConfig { conn_idx, payload } => {
                    match system_config::apply_json_patch(&payload) {
                        Ok(json_body) => {
                            shared.borrow_mut().notify();
                            let body = format!("{json_body}\n");
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                        Err(err) => {
                            let body = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&err)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "400 Bad Request",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::EndSession { conn_idx, request } => {
                    let body = session_end::remote(request);
                    net::finish_http_response(conn_idx, "200 OK", "application/json", body.as_bytes());
                }
                net::PendingHttpAction::ContainersConfig { conn_idx, payload } => {
                    match system_config::apply_container_json(&payload) {
                        Ok(json_body) => {
                            let storage = system_config::discover_storage_snapshot();
                            {
                                let mut s = shared.borrow_mut();
                                s.storage_snapshot = storage;
                                s.notify();
                            }
                            let body = format!("{json_body}\n");
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                        Err(err) => {
                            let body = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&err)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "400 Bad Request",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::IntentsDefault { conn_idx, payload } => {
                    match intents::apply_default_json(&payload) {
                        Ok(json_body) => {
                            {
                                let mut s = shared.borrow_mut();
                                let sel = s.files.selected_path.clone();
                                if !sel.is_empty() {
                                    s.files.intent_resolution =
                                        Some(intents::resolve_for_path(&sel, None));
                                }
                                s.notify();
                            }
                            let body = format!("{json_body}\n");
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                        Err(err) => {
                            let body = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&err)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "400 Bad Request",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::FilesOpen { conn_idx, payload } => {
                    match intents::dispatch_open_json(&payload, &shared) {
                        Ok(json_body) => {
                            let body = format!("{json_body}\n");
                            net::finish_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                        Err(err) => {
                            let body = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&err)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "400 Bad Request",
                                "application/json",
                                body.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::AppSearch { conn_idx, query } => {
                    net_tasks.spawn_http_app_search(conn_idx, query);
                }
                net::PendingHttpAction::AppInstall { conn_idx, payload } => {
                    let res: Result<String, String> = (|| {
                        let val: serde_json::Value = serde_json::from_str(&payload)
                            .map_err(|_| String::from("invalid JSON"))?;
                        let package = val
                            .get("package")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| String::from("missing package name"))?;
                        let source = val
                            .get("source")
                            .and_then(|v| v.as_str())
                            .and_then(app_installer::PackageSource::parse)
                            .unwrap_or(app_installer::PackageSource::Official);
                        let opts = app_installer::InstallOptions {
                            package: String::from(package),
                            source,
                            target_container: val
                                .get("target_container")
                                .and_then(|v| v.as_str())
                                .filter(|s| !s.is_empty())
                                .map(String::from),
                            web: val.get("web").and_then(|v| v.as_bool()).unwrap_or(true),
                            gpu: val.get("gpu").and_then(|v| v.as_bool()).unwrap_or(true),
                            audio: val.get("audio").and_then(|v| v.as_bool()).unwrap_or(true),
                            persistent_home: val
                                .get("persistent_home")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(true),
                            auto_clipboard: val
                                .get("auto_clipboard")
                                .and_then(|v| v.as_bool())
                                .unwrap_or(false),
                        };
                        let msg = app_installer::start_install(opts)?;
                        Ok(format!(
                            "{{\"ok\":true,\"message\":\"{}\"}}\n",
                            tools::json_escape(&msg)
                        ))
                    })();
                    shared.borrow_mut().notify();
                    match res {
                        Ok(b) => net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            b.as_bytes(),
                        ),
                        Err(e) => {
                            let b = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&e)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "400 Bad Request",
                                "application/json",
                                b.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::AppInstallCancel { conn_idx, payload } => {
                    let res: Result<String, (&'static str, String)> = (|| {
                        let val: serde_json::Value = serde_json::from_str(&payload)
                            .map_err(|_| ("400 Bad Request", String::from("invalid JSON")))?;
                        let job_id = match val.get("job_id") {
                            Some(serde_json::Value::Number(n)) => n
                                .as_u64()
                                .filter(|&id| id != 0)
                                .ok_or_else(|| {
                                    (
                                        "400 Bad Request",
                                        String::from("invalid job_id: expected non-zero u64"),
                                    )
                                })?,
                            Some(serde_json::Value::String(s)) => {
                                cranos_runtime::installer::parse_job_id_str(s)
                                    .map_err(|e| ("400 Bad Request", e))?
                            }
                            _ => {
                                return Err((
                                    "400 Bad Request",
                                    String::from("missing or invalid required job_id"),
                                ));
                            }
                        };
                        let msg = app_installer::cancel_install(job_id)
                            .map_err(|e| ("409 Conflict", e))?;
                        Ok(format!(
                            "{{\"ok\":true,\"job_id\":{job_id},\"job_id_str\":\"{job_id}\",\"message\":\"{}\"}}\n",
                            tools::json_escape(&msg)
                        ))
                    })();
                    shared.borrow_mut().notify();
                    match res {
                        Ok(b) => net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            b.as_bytes(),
                        ),
                        Err((status, e)) => {
                            let b = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&e)
                            );
                            net::finish_http_response(
                                conn_idx,
                                status,
                                "application/json",
                                b.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::DisplaySetMode { conn_idx, payload } => {
                    let res: Result<String, String> = (|| {
                        let val: serde_json::Value = serde_json::from_str(&payload)
                            .map_err(|_| String::from("invalid JSON"))?;
                        let name = val
                            .get("name")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| String::from("missing display name"))?;
                        let enabled = val.get("enabled").and_then(|v| v.as_bool()).unwrap_or(true);
                        let width = val.get("width").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                        let height = val.get("height").and_then(|v| v.as_u64()).unwrap_or(0) as u32;
                        let millihz = val.get("millihz").and_then(|v| v.as_u64()).unwrap_or(60000) as u32;
                        let layout = val
                            .get("layout")
                            .and_then(|v| v.as_str())
                            .and_then(cranos_runtime::system_config::DisplayLayout::parse)
                            .unwrap_or(if enabled {
                                cranos_runtime::system_config::DisplayLayout::Mirror
                            } else {
                                cranos_runtime::system_config::DisplayLayout::Off
                            });
                        let pref = cranos_runtime::system_config::DisplayOutputPref {
                            name: String::from(name),
                            enabled,
                            width,
                            height,
                            millihz,
                            layout,
                        };
                        let _ = system_config::apply_change(
                            system_config::ConfigChange::SetDisplayMode(pref),
                        );
                        gpu_bridge::request_display_mode(
                            name, enabled, width, height, millihz, layout,
                        )?;
                        Ok(format!(
                            "{{\"ok\":true,\"queued\":true,\"name\":\"{}\",\"width\":{width},\"height\":{height},\"millihz\":{millihz},\"layout\":\"{}\"}}\n",
                            tools::json_escape(name),
                            layout.as_str()
                        ))
                    })();
                    shared.borrow_mut().notify();
                    match res {
                        Ok(b) => net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            b.as_bytes(),
                        ),
                        Err(e) => {
                            let b = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&e)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "400 Bad Request",
                                "application/json",
                                b.as_bytes(),
                            );
                        }
                    }
                }
                net::PendingHttpAction::VrLaunchGame { conn_idx, payload } => {
                    let res: Result<String, String> = (|| {
                        let val: serde_json::Value = serde_json::from_str(&payload)
                            .map_err(|_| String::from("invalid JSON"))?;
                        let app_id = val
                            .get("app_id")
                            .and_then(|v| v.as_str())
                            .ok_or_else(|| String::from("missing app_id"))?;
                        let eye_per_pass = val
                            .get("eye_per_pass")
                            .and_then(|v| v.as_bool())
                            .unwrap_or(false);
                        let msg = vr_games::launch_vr_game(app_id, eye_per_pass)?;
                        Ok(format!(
                            "{{\"ok\":true,\"message\":\"{}\"}}\n",
                            tools::json_escape(&msg)
                        ))
                    })();
                    shared.borrow_mut().notify();
                    match res {
                        Ok(b) => net::finish_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            b.as_bytes(),
                        ),
                        Err(e) => {
                            let b = format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                tools::json_escape(&e)
                            );
                            net::finish_http_response(
                                conn_idx,
                                "400 Bad Request",
                                "application/json",
                                b.as_bytes(),
                            );
                        }
                    }
                }
            }
        }

        // Dispatch incoming bare-metal OpenAI HTTP API request when LLM is idle
        if active_api.is_none()
            && session.as_ref().is_some_and(|s| !s.is_busy())
            && let Some((conn_idx, req)) = net::take_pending_api_prompt()
        {
            if let Some(sess) = session.as_mut() {
                let (default_think, default_max) = {
                    let s = shared.borrow();
                    (s.thinking, s.max_gen_tokens)
                };
                let max_tok = req.max_tokens.unwrap_or(default_max).clamp(1, 4096);
                let (prompt_tokens, cached_tokens) =
                    sess.start_openai_chat(&req, default_think, max_tok);
                let preview = req
                    .messages
                    .iter()
                    .rev()
                    .find(|m| !m.content.is_empty())
                    .map(|m| m.content.clone())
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
                let req_id = format!("chatcmpl-cranos-{}", api_req_seq);
                let rtc = power::rtc_utc();
                let created = openai::rtc_to_unix_secs(
                    rtc.year,
                    rtc.month,
                    rtc.day,
                    rtc.hour,
                    rtc.minute,
                    rtc.second,
                );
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
                    active_api = Some(ActiveApiStream {
                        conn_idx,
                        req_id,
                        req_seq: api_req_seq,
                        created,
                        model,
                        stream: req.stream,
                        include_usage: req.include_usage,
                        external_tools,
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
        }

        // Refresh UI network summary and enforce active watchdog policy (explicit ESP and/or Slot B trial).
        let now_net = cpu::now_nanos();
        if now_net.saturating_sub(last_net_check_ns) >= 1_000_000_000 {
            last_net_check_ns = now_net;
            let active_watchdog_secs = hw_watchdog::active_timeout_secs();
            if active_watchdog_secs > 0 {
                watchdog_activity_ns = watchdog_activity_ns.max(net::last_remote_activity_ns());
                if session.as_ref().is_some_and(LlmSession::is_busy) {
                    watchdog_activity_ns = now_net;
                }
                let elapsed_s = (now_net.saturating_sub(watchdog_activity_ns) / 1_000_000_000) as u32;
                match hw_watchdog::check_elapsed(elapsed_s) {
                    cranos_boot_info::watchdog::WatchdogDeadline::Expired => {
                        if !session_end::is_active() {
                            kprintln!(
                                "[watchdog] {}s unattended timeout expired -> rebooting to default OS",
                                active_watchdog_secs
                            );
                            hda::stop();
                            let _ = session_end::request(Goal::Restart { entry: None }, Origin::Watchdog);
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
            s.sys.input_summary = format!(
                "{} xHCI ctrl / {} USB HID + PS/2",
                cur_usb_ctrls, cur_usb_hids
            );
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
            && ui.active_window_state().is_some_and(live_window::is_dedicated_guest_window)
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
        let dragged = ui.pressed_window_state().and_then(live_window::v2_host_id_for_state);
        if was_guest_target != now_guest_target && (dragged.is_none() || dragged != was_guest_target) {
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
            let presses = matches!(ev, InputEvent::KeyDown { .. } | InputEvent::MouseButton { pressed: true, .. });
            if idle.used(cpu::now_nanos()) && presses {
                input::stop_repeat();
                continue;
            }
            if let Some(cover) = &mut cover {
                if cover.takes(&keyed) {
                    input_triggered_render = true;
                    continue;
                }
                if let RoutedInput::Consumed(true) | RoutedInput::WheelConsumed(true) = route_host_input(
                    cover.host(),
                    &keyed,
                    boot_info.fb.width,
                    boot_info.fb.height,
                    ui_scale,
                    &mut cursor_x,
                    &mut cursor_y,
                    &mut cursor_moved,
                    &mut pointer_dirty,
                ) {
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
                InputEvent::KeyDown { key: KeyCode::Delete, .. } => delete_held = true,
                InputEvent::KeyUp { key: KeyCode::Delete } => delete_held = false,
                _ => {}
            }
            if let InputEvent::KeyDown { key, shift, ctrl, alt } = ev {
                let asked = shared.borrow().desktop.end_dialog;
                if key == KeyCode::Delete && ctrl && alt {
                    // Each new press goes one step on, so a computer without a pointer can do it. A
                    // held key repeats its down event. Such a repeat confirms nothing.
                    let next = match asked {
                        Some(wish) => Some(UiAction::EndSession(wish)).filter(|_| !delete_was_held),
                        None if session_end::is_active() => {
                            let next = UiAction::EndAnyway(session_end::SESSION);
                            Some(next).filter(|_| !delete_was_held && session_end::panel_was_read())
                        }
                        None => Some(UiAction::AskEnd(Goal::Restart { entry: None })),
                    };
                    shared.borrow_mut().actions.extend(next);
                    input_triggered_render = true;
                    continue;
                }
                if key == KeyCode::Enter && asked.is_none() && session_end::asks_about_loss() {
                    shared.borrow_mut().actions.push(UiAction::CancelEnd(session_end::SESSION));
                    input_triggered_render = true;
                    continue;
                }
                if asked.is_some() || shared.borrow().desktop.link_question.is_some() {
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
                        shared.borrow_mut().actions.push(UiAction::HotkeyCancelRecord);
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
                        if let Ok(chord) = cranos_runtime::hotkeys::HotkeyChord::new(mods, key_tok) {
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
                    let focused_label = v2_focused_wid
                        .and_then(|_| live_window::v2_focused_label().map(|(_, lbl, _)| lbl))
                        .or_else(|| foc.map(|id| String::from(id.title())));
                    cranos_runtime::focus_contract::FocusSnapshot {
                        focused_window: target,
                        effective_target: target,
                        owning_run: None,
                        owning_app: None,
                        focused_label,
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
                        if decision == cranos_runtime::focus_contract::KeyDownDecision::InvokeHostGlobal {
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
                                    s.actions.push(UiAction::WinOpen(
                                        desktop::AppId::from_builtin_boot_app(b),
                                    ));
                                }
                                cranos_runtime::hotkeys::HotkeyAction::LaunchApp(app_id) => {
                                    s.actions.push(UiAction::LaunchAppRecord(app_id));
                                }
                            }
                            input_triggered_render = true;
                            continue;
                        } else if decision == cranos_runtime::focus_contract::KeyDownDecision::Swallow {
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
                        if decision == cranos_runtime::focus_contract::KeyDownDecision::InvokeHostGlobal
                            && cranpose::menu_host::dispatch_shortcut(sc)
                        {
                            shared.borrow_mut().notify();
                            input_triggered_render = true;
                            continue;
                        } else if decision == cranos_runtime::focus_contract::KeyDownDecision::Swallow {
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
            if let InputEvent::KeyUp { .. } = ev {
                if key_code != 0 {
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
            }
            // The open launcher takes the keys before every window.
            if let InputEvent::KeyDown { key, shift, ctrl, alt } = ev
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
                shared.borrow_mut().actions.push(UiAction::WinOpen(desktop::AppId::Terminal));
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
                let presses = matches!(ev, InputEvent::KeyDown { key: KeyCode::Enter | KeyCode::Char(' '), .. })
                    && reader == KeyReader::Cranpose
                    && cranpose_ui::keyboard_focus_visible();
                let ring = if presses { ui.controls().into_iter().find(|control| control.focused) } else { None };
                shared.borrow_mut().ring_place = ring.map(|control| (control.x, control.y + control.h));
            }
            let routed = match ev {
                InputEvent::KeyDown { key, shift, ctrl, alt } if reader == KeyReader::Window => {
                    ui.set_modifiers(Modifiers { shift, ctrl, alt, meta: ui.modifiers().meta });
                    RoutedInput::UnhandledKeyDown { key, ctrl, alt }
                }
                InputEvent::KeyDown { .. } if reader == KeyReader::Nobody => RoutedInput::Consumed(false),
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
                    let moves = matches!(key, KeyCode::Up | KeyCode::Down | KeyCode::PageUp | KeyCode::PageDown);
                    // A field gets the typed letter. The shortcuts below compare the Latin one.
                    match keyed.shortcut(key) {
                        // Files knows Enter and Escape for a name.
                        _ if (moves || !repeat) && files_ui::key(&shared, key, ctrl, alt, ui.modifiers().shift) => {}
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
                            shared.borrow_mut().scroll_app_to_end(desktop::AppId::Triage);
                        }
                        KeyCode::Escape if in_triage && !in_triage_text => {
                            shared.borrow_mut().actions.push(UiAction::ToggleTriage);
                        }
                        KeyCode::Char('r' | 'R') if in_triage && !in_triage_text && !ctrl && !alt => {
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
                            if s.sys.has_model {
                                s.actions.push(UiAction::CloseModelChooser);
                            }
                        }
                        _ if in_chooser => {}
                        KeyCode::Char(c) if ctrl && (c == 'c' || c == 'C') => {
                            shared.borrow_mut().actions.push(UiAction::StopGeneration);
                        }
                        KeyCode::Char('f' | 'F') if ctrl && shared.borrow().desktop.is_focused(desktop::AppId::Files) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.active_input = desktop::InputTarget::FilesSearch;
                            s.notify();
                        }
                        KeyCode::Char(c) if ctrl && (c == 'l' || c == 'L') => {
                            if active_input == desktop::InputTarget::TerminalCmd {
                                shared.borrow_mut().actions.push(UiAction::TerminalExec(String::from("clear")));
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
                                    shared.borrow_mut().actions.push(UiAction::SendPrompt(draft));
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
                                shared.borrow_mut().actions.push(UiAction::SaveContainerDraft);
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
                            } else {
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
                                kprintln!("[ram-app] {} -> {} ({}us)", path, r.return_val, r.elapsed_us);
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
                        shared.borrow_mut().desktop.open_or_focus(desktop::AppId::Chat);
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Chat);
                        let max_tok = shared.borrow().max_gen_tokens;
                        start_prompt(&shared, &mut session, text, false, false, max_tok);
                    }
                }
                UiAction::ApproveClipboard(binding, shown) => {
                    let now = cpu::now_nanos();
                    let msg = match clipboard::approve_container(binding, Some(shown)) {
                        Ok((g, label)) => format!("Clipboard #{g} sent to {label}"),
                        Err(e) => format!("Clipboard: {e}"),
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
                                cranos_runtime::clipboard::ClipboardPolicy::Auto => format!("{label} reads the clipboard without a question"),
                                cranos_runtime::clipboard::ClipboardPolicy::Manual => format!("{label} gets the clipboard only from you"),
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
                        sh.desktop.show_toast(
                            String::from("The clipboard holds this text again"),
                            now,
                        );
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
                    sh.desktop.show_toast(String::from("Clipboard cleared"), now);
                    sh.notify();
                }
                UiAction::SetAudioConfig(audio_cfg) => {
                    let now = cpu::now_nanos();
                    match audio::apply_config(audio_cfg) {
                        Ok(applied) => {
                            let label = if applied.muted {
                                String::from("Audio muted")
                            } else {
                                format!(
                                    "Audio: {}% ({})",
                                    applied.volume_pct,
                                    applied.output_sink.label()
                                )
                            };
                            let mut sh = shared.borrow_mut();
                            sh.desktop.show_toast(label, now);
                            sh.notify();
                        }
                        Err(err) => {
                            let mut sh = shared.borrow_mut();
                            sh.desktop.show_toast(format!("The sound setting did not change: {err}"), now);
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
                    s.power_label = String::from(prof.label());
                    s.thermal_pill = power::format_header_pill();
                    s.notify();
                }
                UiAction::StopGeneration => {
                    if let Some(sess) = session.as_mut() {
                        sess.stop();
                        let mut s = shared.borrow_mut();
                        s.phase = SessionPhase::Idle;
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
                    s.power_label = String::from(prof.label());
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
                    let refreshed = ext4::discover_models();
                    let mut s = shared.borrow_mut();
                    s.discovered_models = refreshed;
                    s.models_scanned = true;
                    s.load_error = None;
                    s.notify();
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
                                String::from("Cranpose Demo on CPU (unload LLM for RTX GPU, Esc exits)")
                            } else {
                                String::from("Cranpose Demo on CPU (Esc to exit)")
                            };
                            kprintln!("[demo] {}", msg);
                            demo_ui = Some(sess);
                            shared.borrow_mut().desktop.show_toast(msg, cpu::now_nanos());
                        }
                        Err(err) => {
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(format!("Demo failed: {}", err), cpu::now_nanos());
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
                    }
                    let load_ctx = nvgpu_qwen4::effective_max_seq_len(max_seq_len);
                    load_discovered_model(
                        idx,
                        load_ctx,
                        cranos_runtime::boot_profile::BootProfile::new(),
                        &shared,
                        &mut session,
                        &mut ui,
                        &mut hw_fb,
                        cursor_moved,
                    );
                }
                UiAction::UnloadModel => {
                    if session.is_some() {
                        session = None;
                        mem::release_model_arena();
                        vram_arbiter::set_llm_loaded(false);
                        net::set_active_model(None);
                        net::record_model_unloaded();
                        kprintln!("[llm] Unloaded active model and released Model Arena");
                    }
                    if nvgpu::is_ready() {
                        let _ = nvgpu::unload_gsp();
                    }
                    let mut s = shared.borrow_mut();
                    apply_session_summary(&mut s.sys, None);
                    s.active_model_idx = None;
                    s.gpu_ready = nvgpu::is_ready();
                    s.gpu_status = effective_gpu_status(s.gpu_ready, gpu_bridge::desktop_status());
                    s.messages.clear();
                    s.draft.clear();
                    s.perf = PerfMetrics::default();
                    s.phase = SessionPhase::Idle;
                    s.desktop.open_or_focus(desktop::AppId::Models);
                    s.notify();
                    drop(s);
                    let _ = raise_builtin_window(&mut ui, desktop::AppId::Models);
                }
                UiAction::ToggleTriage => {
                    let opening = !shared.borrow().desktop.is_visible(desktop::AppId::Triage);
                    if opening {
                        let rep = forensics::triage_report();
                        let storage = system_config::discover_storage_snapshot();
                        {
                            let mut s = shared.borrow_mut();
                            s.triage_report = rep;
                            s.storage_snapshot = storage;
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
                    let rep = forensics::triage_report();
                    let mut s = shared.borrow_mut();
                    s.triage_report = rep;
                    s.scroll_app_to_top(desktop::AppId::Triage);
                    s.notify();
                }
                UiAction::CheckMemory => {
                    memory_check::again();
                    shared.borrow_mut().notify();
                }
                UiAction::RefreshStorage => {
                    let storage = system_config::discover_storage_snapshot();
                    let mut s = shared.borrow_mut();
                    s.storage_snapshot = storage;
                    s.notify();
                }
                UiAction::RefreshDisplays => {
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
                    let save_err =
                        system_config::apply_change(system_config::ConfigChange::SetDisplayMode(
                            pref,
                        ))
                        .err();
                    let msg = match gpu_bridge::request_display_mode(
                        &name, enabled, width, height, millihz, layout,
                    ) {
                        Ok(()) => {
                            let base = if enabled {
                                format!(
                                    "Applying {name}: {width}x{height} @ {} Hz ({})",
                                    (millihz + 500) / 1000,
                                    layout.label()
                                )
                            } else {
                                format!("Disabling {name}...")
                            };
                            if let Some(e) = save_err {
                                format!("{base}. This choice was not saved: {e}")
                            } else {
                                base
                            }
                        }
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
                        s.desktop.show_toast(msg, cpu::now_nanos());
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
                            cranos_runtime::user_message::network_refresh_failure(&err)
                        }
                    };
                    let mut s = shared.borrow_mut();
                    s.wifi.notice = cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone());
                    s.desktop.show_toast(msg, cpu::now_nanos());
                    s.notify();
                }
                UiAction::WifiScan => {
                    let notice = match wifi::request_scan() {
                        Ok(()) => cranos_runtime::wifi::notice::WifiUiNotice::Scanning,
                        Err(err) => cranos_runtime::wifi::notice::WifiUiNotice::Message(
                            format!("Wi-Fi scan failed: {err}"),
                        ),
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
                        Ok(()) => (
                            cranos_runtime::wifi::notice::WifiUiNotice::Connecting {
                                target_ssid: ssid.clone(),
                            },
                            format!("Connecting to '{ssid}'..."),
                        ),
                        Err(err) => {
                            let msg = format!("Wi-Fi connect failed: {err}");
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
                        Ok(()) => (
                            cranos_runtime::wifi::notice::WifiUiNotice::Connecting {
                                target_ssid: ssid.clone(),
                            },
                            format!("Connecting to saved profile '{ssid}'..."),
                        ),
                        Err(err) => {
                            let msg = format!("Wi-Fi connect failed: {err}");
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
                        Err(err) => format!("Wi-Fi disconnect failed: {err}"),
                    };
                    let mut s = shared.borrow_mut();
                    s.wifi.clear_passphrase();
                    s.wifi.notice = cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone());
                    s.desktop.show_toast(msg, cpu::now_nanos());
                    s.notify();
                }
                UiAction::WifiForget(ssid) => {
                    let msg = match wifi::forget_profile(&ssid) {
                        Ok(true) => format!("Removed saved Wi-Fi profile '{ssid}'"),
                        Ok(false) => format!("Saved profile '{ssid}' not found"),
                        Err(err) => format!("Forget failed: {err}"),
                    };
                    let mut s = shared.borrow_mut();
                    s.wifi.notice = cranos_runtime::wifi::notice::WifiUiNotice::Message(msg.clone());
                    s.desktop.show_toast(msg, cpu::now_nanos());
                    s.notify();
                }
                UiAction::UpdateConfig(change) => {
                    shared.borrow_mut().desktop.dock_pull = None;
                    match system_config::apply_change(change) {
                        Ok(_) => {
                            let _ = app_registry::refresh();
                            let storage = system_config::discover_storage_snapshot();
                            let mut s = shared.borrow_mut();
                            s.storage_snapshot = storage;
                            // The control shows the new value. Only a failure needs a message.
                            s.notify();
                        }
                        Err(err) => {
                            let mut s = shared.borrow_mut();
                            s.desktop
                                .show_toast(format!("The setting was not saved: {err}"), cpu::now_nanos());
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
                            format!("The storage service did not start: {err}"),
                            cpu::now_nanos(),
                        );
                        s.notify();
                    }
                },
                UiAction::StopStorageService => {
                    let text = match storage_bridge::sync_and_unmount_all() {
                        Ok(()) => String::from("All disks of the storage service are ejected"),
                        Err(why) => why,
                    };
                    let mut s = shared.borrow_mut();
                    s.desktop.show_toast(text, cpu::now_nanos());
                    s.notify();
                }
                UiAction::OpenContainerEditor(idx_opt) => {
                    let storage = system_config::discover_storage_snapshot();
                    let draft = idx_opt.and_then(|idx| {
                        live_window::catalog()
                            .get(idx)
                            .map(|e| ui::ContainerEditorDraft::from_entry(idx, e))
                    });
                    let mut s = shared.borrow_mut();
                    s.storage_snapshot = storage;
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
                        image,
                        program,
                        has_venus,
                        has_audio,
                        has_vfs_ro,
                    ));
                    s.desktop.active_input = desktop::InputTarget::ContainerLabel;
                    s.notify();
                }
                UiAction::SaveContainerDraft => {
                    let draft_opt = shared.borrow().container_editor.clone();
                    if let Some(draft) = draft_opt {
                        let res = draft
                            .into_entry()
                            .map_err(String::from)
                            .and_then(|entry| system_config::upsert_container_entry(draft.index, entry));
                        match res {
                            Ok(()) => {
                                let storage = system_config::discover_storage_snapshot();
                                let mut s = shared.borrow_mut();
                                s.storage_snapshot = storage;
                                s.container_editor = None;
                                if s.desktop.active_input == desktop::InputTarget::ContainerLabel {
                                    s.desktop.active_input = desktop::InputTarget::None;
                                }
                                s.desktop.show_toast(
                                    format!("Saved the container {}", draft.label),
                                    cpu::now_nanos(),
                                );
                                s.notify();
                            }
                            Err(err) => {
                                let mut s = shared.borrow_mut();
                                s.desktop.show_toast(
                                    format!("The container was not saved: {err}"),
                                    cpu::now_nanos(),
                                );
                                s.notify();
                            }
                        }
                    }
                }
                UiAction::RemoveContainer(idx) => match system_config::remove_container_entry(idx) {
                    Ok(()) => {
                        let storage = system_config::discover_storage_snapshot();
                        let mut s = shared.borrow_mut();
                        s.storage_snapshot = storage;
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
                            format!("The container was not removed: {err}"),
                            cpu::now_nanos(),
                        );
                        s.notify();
                    }
                },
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
                                forensics::triage_report()
                            } else {
                                s.triage_report.clone()
                            }
                        };
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Chat);
                        let excerpt: String = report.chars().take(2400).collect();
                        let prompt = format!(
                            "Diagnose this live bare-metal hardware triage report. Highlight any critical hardware faults, explain the likely root causes, and list concrete rescue steps:\n\n{}",
                            excerpt
                        );
                        let max_tok = shared.borrow().max_gen_tokens;
                        start_prompt(&shared, &mut session, prompt, true, false, max_tok);
                    }
                }
                UiAction::OpenApplication(handle) => {
                    let result = applications::open(handle);
                    {
                        let mut s = shared.borrow_mut();
                        s.desktop.close_popovers();
                        if let Err(message) = &result {
                            s.desktop.show_toast(message.clone(), cpu::now_nanos());
                        }
                        s.notify();
                    }
                    if result.is_ok()
                        && let Some(state) = applications::window_state(handle)
                    {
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
                UiAction::ShowContainers { dock } => {
                    let id = desktop::AppId::Guest;
                    let top = ui
                        .top_normal_window()
                        .is_some_and(|(title, state)| is_builtin_window(id, title, state));
                    if live_window::shows_guest() || !(dock && top && shared.borrow().desktop.is_focused(id)) {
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
                    if !temporary
                        && let Some(idx) = entry
                        && let Some(binding) = live_window::running_binding_for_app(idx)
                        && live_window::focus_live_surface(binding)
                    {
                        open_builtin_window(&mut ui, &shared, desktop::AppId::Guest);
                        continue;
                    }
                    let result = tools::start_guest(entry, temporary);
                    if result.starts_with("error:") {
                        let mut s = shared.borrow_mut();
                        s.desktop.show_toast(result, cpu::now_nanos());
                        s.notify();
                    } else {
                        let mut s = shared.borrow_mut();
                        s.desktop.launcher = None;
                        s.desktop.open_or_focus(desktop::AppId::Guest);
                        s.notify();
                    }
                }
                UiAction::OpenOrResumeContainer(idx) => {
                    if let Some(window) = live_window::window_of_program(idx) {
                        let mut s = shared.borrow_mut();
                        s.actions.push(UiAction::FocusV2Window(window));
                        s.notify();
                    } else if let Some(binding) = live_window::running_binding_for_app(idx)
                        && live_window::focus_live_surface(binding)
                    {
                        open_builtin_window(&mut ui, &shared, desktop::AppId::Guest);
                    } else {
                        let catalog = live_window::catalog();
                        let temporary = catalog
                            .get(idx)
                            .is_some_and(system_config::default_temporary);
                        let result = tools::start_guest(Some(idx), temporary);
                        if result.starts_with("error:") {
                            let mut s = shared.borrow_mut();
                            s.desktop.show_toast(result, cpu::now_nanos());
                            s.notify();
                        } else {
                            open_builtin_window(&mut ui, &shared, desktop::AppId::Guest);
                        }
                    }
                }
                UiAction::SelectGuest(from, to) => {
                    if live_window::select(from, to) {
                        shared.borrow_mut().notify();
                    }
                }
                action @ (UiAction::CloseGuest(surface) | UiAction::QuitGuest(surface)) => {
                    let quits = matches!(action, UiAction::QuitGuest(_));
                    live_window::close_and_show_next(surface, if quits { live_window::quit } else { live_window::close });
                    shared.borrow_mut().notify();
                }
                UiAction::ShowGuest { binding, dock } => {
                    let shown = live_window::common_guests()
                        .iter()
                        .any(|guest| guest.binding == binding && guest.shown);
                    let next = if dock && shown {
                        live_window::use_guest(binding);
                        UiAction::WinDockClick(desktop::AppId::Guest)
                    } else if live_window::focus_live_surface(binding) {
                        UiAction::WinOpen(desktop::AppId::Guest)
                    } else {
                        continue;
                    };
                    let mut s = shared.borrow_mut();
                    s.actions.push(next);
                    s.notify();
                }
                UiAction::QuitProgram(window) => live_window::quit_programs(&[window]),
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
                    if let Some((arch, path, _)) = prev
                        && let Ok((art, us)) = zim::read_article(&arch, &path, 6000, 0, false)
                    {
                        let mut s = shared.borrow_mut();
                        s.kiwix.selected_archive = art.archive.clone();
                        s.kiwix.article_title = art.title;
                        s.kiwix.article_archive = art.archive;
                        s.kiwix.article_path = art.path;
                        s.kiwix.article_text = art.content;
                        s.kiwix.article_offset = art.offset;
                        s.kiwix.article_total = art.total_chars;
                        s.kiwix.status = format!(
                            "Back in {}.{} ms ({} chars)",
                            us / 1000,
                            (us % 1000) / 100,
                            art.total_chars
                        );
                        s.scroll_app_to_top(desktop::AppId::Kiwix);
                        s.notify();
                    }
                }
                UiAction::KiwixRescan => {
                    defer_zims = false;
                    let list = zim::discover(true);
                    let mut s = shared.borrow_mut();
                    s.kiwix.status = format!("Found {}", ui_kit::counted(list.len(), "archive", "archives"));
                    s.kiwix.catalog = list;
                    s.notify();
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
                        match zim::search(&q, Some(&arch), Some(&mode), 15) {
                            Ok((hits, used, us)) => {
                                let mut s = shared.borrow_mut();
                                s.kiwix.status = format!(
                                    "{} in {}.{} ms ({})",
                                    ui_kit::counted(hits.len(), "match", "matches"),
                                    us / 1000,
                                    (us % 1000) / 100,
                                    used
                                );
                                s.kiwix.hits = hits;
                                s.kiwix.article_text.clear();
                                s.scroll_app_to_top(desktop::AppId::Kiwix);
                                s.notify();
                            }
                            Err(e) => {
                                let mut s = shared.borrow_mut();
                                s.kiwix.status = format!("Error: {}", e);
                                s.notify();
                            }
                        }
                    }
                }
                UiAction::KiwixOpen {
                    archive,
                    path,
                    offset,
                } => match zim::read_article(&archive, &path, 6000, offset, false) {
                    Ok((art, us)) => {
                        let mut s = shared.borrow_mut();
                        if offset == 0
                            && !s.kiwix.article_path.is_empty()
                            && (s.kiwix.article_path != art.path
                                || s.kiwix.article_archive != art.archive)
                        {
                            let pa = s.kiwix.article_archive.clone();
                            let pp = s.kiwix.article_path.clone();
                            let pt = s.kiwix.article_title.clone();
                            if s.kiwix.history.len() >= 24 {
                                s.kiwix.history.remove(0);
                            }
                            s.kiwix.history.push((pa, pp, pt));
                        }
                        s.kiwix.selected_archive = art.archive.clone();
                        s.kiwix.article_title = art.title;
                        s.kiwix.article_archive = art.archive;
                        s.kiwix.article_path = art.path;
                        s.kiwix.article_text = art.content;
                        s.kiwix.article_offset = art.offset;
                        s.kiwix.article_total = art.total_chars;
                        s.kiwix.status = format!(
                            "Loaded in {}.{} ms ({} chars)",
                            us / 1000,
                            (us % 1000) / 100,
                            art.total_chars
                        );
                        s.scroll_app_to_top(desktop::AppId::Kiwix);
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.kiwix.status = format!("Read error: {}", e);
                        s.notify();
                    }
                },
                UiAction::FilesNavigate(path) => files_ui::navigate(&shared, path),
                UiAction::FilesToggleHidden => {
                    let mut s = shared.borrow_mut();
                    s.files.show_hidden = !s.files.show_hidden;
                    s.scroll_app_to_top(desktop::AppId::Files);
                    s.notify();
                }
                UiAction::FilesStep(step) => files_ui::step(&ui::UiHandle(Rc::clone(&shared)), step),
                UiAction::FilesSelect(path) => files_ui::select(&path, &shared),
                UiAction::FilesOpen(path) => {
                    if let Err(e) = intents::dispatch_open(&path, None, None, &shared) {
                        let mut s = shared.borrow_mut();
                        s.files.status = format!("Open error: {}", e);
                        s.desktop.show_toast(format!("The file did not open: {e}"), cpu::now_nanos());
                        s.notify();
                    }
                }
                UiAction::OpenLink { question, allow } => links::open(&shared, &question, allow),
                UiAction::FilesOpenWith { path, target } => {
                    if let Err(e) = intents::dispatch_open(&path, None, Some(target), &shared) {
                        let mut s = shared.borrow_mut();
                        s.files.status = format!("Open With error: {}", e);
                        s.desktop.show_toast(format!("The file did not open: {e}"), cpu::now_nanos());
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
                        let sel = s.files.selected_path.clone();
                        if !sel.is_empty() {
                            s.files.intent_resolution =
                                Some(intents::resolve_for_path(&sel, Some(verb)));
                        }
                        s.files.status = format!("Saved default for {} ({})", media.mime(), verb.as_str());
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.files.status = format!("Save default failed: {e}");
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
                            let sel = s.files.selected_path.clone();
                            if !sel.is_empty() {
                                s.files.intent_resolution =
                                    Some(intents::resolve_for_path(&sel, Some(verb)));
                            }
                            s.files.status = format!("Reset default for {}", media.mime());
                            s.notify();
                        }
                        Err(e) => {
                            let mut s = shared.borrow_mut();
                            s.files.status = format!("Reset default failed: {e}");
                            s.notify();
                        }
                    }
                }
                UiAction::FilesBuildIndex(path) => match search_index::build_index(&path, 4000, 64) {
                    Ok(st) => {
                        let mut s = shared.borrow_mut();
                        s.files.status =
                            format!("Indexed {} files of {} in {} ms", st.docs, st.root, st.elapsed_ms);
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.files.status = format!("Index error: {}", e);
                        s.notify();
                    }
                },
                UiAction::FilesQuery => {
                    let (q, m) = {
                        let s = shared.borrow();
                        (s.files.search_query.clone(), s.files.search_mode.clone())
                    };
                    if q.trim().is_empty() {
                        let mut s = shared.borrow_mut();
                        s.files.search = None;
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
                                s.files.status = format!("Searched in {us} us");
                                s.files.search = Some(files_ui::FilesSearch::Hits(hits.into()));
                                s.files.reading = false;
                                s.notify();
                            }
                            Err(e) => {
                                let mut s = shared.borrow_mut();
                                s.files.status = format!("Search error: {}", e);
                                s.notify();
                            }
                        }
                    }
                }
                UiAction::EditorNew => {
                    let mut s = shared.borrow_mut();
                    let is_asm = s.editor.is_asm;
                    s.editor.load_source(
                        if is_asm { "untitled.asm" } else { "untitled.cs" },
                        if is_asm { "mov rax, 42\nret" } else { "return 42;" },
                        is_asm,
                    );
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
                            s.editor.load_source(&path, &src, is_asm);
                            s.editor.dirty = false;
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
                    let clean = raw_name.trim().trim_start_matches("/ram/");
                    let target = if clean.is_empty() {
                        String::from("/ram/scratch.cs")
                    } else {
                        format!("/ram/{}", clean)
                    };
                    match cranscript::ram_hot_reload(&target, &src) {
                        Ok(n) => {
                            let mut s = shared.borrow_mut();
                            s.editor.dirty = false;
                            s.editor.ram_files = cranscript::ram_list();
                            s.editor.output_ok = true;
                            s.editor.last_error.clear();
                            s.editor.status = format!("Reloaded {} ({} B)", target, n);
                            s.desktop.show_toast(
                                format!("Loaded {target} again, {}", cranos_shell::files::bytes_text(n as u64)),
                                cpu::now_nanos(),
                            );
                            s.notify();
                        }
                        Err(e) => {
                            let mut s = shared.borrow_mut();
                            s.editor.output = format!(
                                "Atomic reload rejected (prior /ram file kept):\n{}",
                                e
                            );
                            s.editor.last_error = e;
                            s.editor.status = String::from("Reload rejected (prior kept)");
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
                                let sc0 = ok
                                    .scratch_nonzero_qwords
                                    .first()
                                    .map(|(i, v)| format!("scratch[{}]={}", i, v))
                                    .unwrap_or_else(|| format!("{} bytes code", ok.code_bytes));
                                let mut s = shared.borrow_mut();
                                s.editor.output = format!(
                                    "Ring-3 W^X+NX OK\nRAX = {} ({:#x})  |  {}\nElapsed: {} ns",
                                    ok.rax, ok.rax, sc0, ok.elapsed_ns
                                );
                                s.editor.output_ok = true;
                                s.editor.last_error.clear();
                                s.editor.status = format!("Ring-3 OK ({} ns)", ok.elapsed_ns);
                                s.notify();
                            }
                            Err(e) => {
                                let msg = format!("{:?}", e);
                                let mut s = shared.borrow_mut();
                                s.editor.output = msg.clone();
                                s.editor.last_error = msg;
                                s.editor.output_ok = false;
                                s.editor.status = String::from("Ring-3 fault/error");
                                s.notify();
                            }
                        }
                    } else {
                        match cranscript::run_script(&src, None) {
                            Ok(r) => {
                                let mut msg = String::new();
                                if !r.output.is_empty() {
                                    msg.push_str(&r.output);
                                    if !msg.ends_with('\n') {
                                        msg.push('\n');
                                    }
                                }
                                msg.push_str(&format!("=> {} ({} us)", r.return_val, r.elapsed_us));
                                let mut s = shared.borrow_mut();
                                s.editor.output = msg;
                                s.editor.output_ok = true;
                                s.editor.last_error.clear();
                                s.editor.status = format!("CranScript OK ({} us)", r.elapsed_us);
                                s.notify();
                                if r.drew_canvas {
                                    need_full_repaint = true;
                                    hold_static_canvas = !r.interactive_canvas;
                                }
                            }
                            Err(e) => {
                                let mut s = shared.borrow_mut();
                                s.editor.output = e.message.clone();
                                s.editor.last_error = e.message;
                                s.editor.output_ok = false;
                                s.editor.status = String::from("CranScript error");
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
                        let prompt = if fix_mode && !err.is_empty() {
                            format!(
                                "Fix this error in `{}`:\n{}\n\n```{}\n{}\n```",
                                fname, err, lang, src
                            )
                        } else {
                            format!(
                                "Briefly review and suggest one improvement for `{}`:\n\n```{}\n{}\n```",
                                fname, lang, src
                            )
                        };
                        shared.borrow_mut().desktop.open_or_focus(desktop::AppId::Chat);
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Chat);
                        start_prompt(&shared, &mut session, prompt, false, false, max_tok);
                    }
                }
                UiAction::OpenSnippetInEditor { name, code, is_asm } => {
                    {
                        let mut s = shared.borrow_mut();
                        s.editor.load_source(&name, &code, is_asm);
                        s.editor.ram_files = cranscript::ram_list();
                        s.desktop.open_or_focus(desktop::AppId::Editor);
                        s.desktop.show_toast(
                            format!("Opened {} in Code Studio", name),
                            cpu::now_nanos(),
                        );
                        s.notify();
                    }
                    let _ = raise_builtin_window(&mut ui, desktop::AppId::Editor);
                }
                UiAction::RunCodeSnippet { code, is_asm } => {
                    {
                        let mut s = shared.borrow_mut();
                        s.editor.load_source(
                            if is_asm { "snippet.asm" } else { "snippet.cs" },
                            &code,
                            is_asm,
                        );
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
                        s.terminal.push(3, String::from("error: terminal command exceeds 2048-byte limit"));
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
                            s.terminal.push(1, format!("> {}", trimmed));
                        }
                        let (kind, out, drew, inter) = match tools::terminal_command(trimmed, &mut terminal_build) {
                            Some((kind, out)) => (kind, out, false, false),
                            None => desktop::exec_terminal(trimmed),
                        };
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
                UiAction::AskAiAbout { title, excerpt } => {
                    if !session.as_ref().is_some_and(LlmSession::is_busy) && session.is_some() {
                        shared.borrow_mut().desktop.open_or_focus(desktop::AppId::Chat);
                        let _ = raise_builtin_window(&mut ui, desktop::AppId::Chat);
                        let prompt = format!(
                            "Summarize the key points from `{}`:\n\n{}",
                            title, excerpt
                        );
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
                    let (_, apps, _) = app_registry::refresh();
                    let mut s = shared.borrow_mut();
                    if tell {
                        let found = format!("Found {}", ui_kit::counted(apps.len(), "program", "programs"));
                        s.desktop.show_toast(found, cpu::now_nanos());
                    }
                    s.notify();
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
                        Err(e) => format!("Warm pool failed: {e}"),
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
                        let _ = system_config::apply_change(system_config::ConfigChange::SetHotkey(
                            cur,
                        ));
                        shared.borrow_mut().notify();
                    }
                }
                UiAction::HotkeyAddApp(app_id) => {
                    let id = cranos_runtime::app_model::sanitize_id(&format!("hk_{app_id}"));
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
                UiAction::AskEnd(goal) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.close_popovers();
                    let returns = matches!(goal, Goal::Restart { .. }) && system_config::reopens_programs();
                    s.desktop.end_dialog = Some(Wish { goal, returns });
                    s.notify();
                }
                UiAction::AskSave => {
                    let mut s = shared.borrow_mut();
                    s.desktop.close_popovers();
                    s.desktop.end_dialog = Some(Wish { goal: Goal::PowerOff, returns: true });
                    s.notify();
                }
                UiAction::ReopenPrograms(returns) => {
                    let change = system_config::ConfigChange::SetReopen(returns);
                    if let Err(why) = system_config::apply_change(change) {
                        kprintln!("[session] {why}");
                    }
                    let mut s = shared.borrow_mut();
                    if let Some(wish) = &mut s.desktop.end_dialog {
                        wish.returns = returns;
                    }
                    s.notify();
                }
                UiAction::AnswerReopen(starts_new) => {
                    reopen::answer(starts_new);
                    shared.borrow_mut().notify();
                }
                UiAction::EndSession(wish) => {
                    let mut s = shared.borrow_mut();
                    s.desktop.close_popovers();
                    let asked = if wish.returns {
                        session_end::request_return(wish.goal, &s.desktop)
                    } else {
                        session_end::request(wish.goal, Origin::Person)
                    };
                    if let Err(why) = asked {
                        s.desktop.show_toast(why.into(), cpu::now_nanos());
                    }
                    s.notify();
                }
                UiAction::CancelEnd(panel) => session_end::cancel(panel),
                UiAction::ShowWaiting(panel) => session_end::show(panel),
                UiAction::EndAnyway(panel) => session_end::anyway(panel),
                // Without a password the page says how to set one.
                UiAction::LockScreen => {
                    if !lock_screen::lock() {
                        shell_ui::open_settings(&shared, system_ui::SystemTab::LockScreen)();
                    }
                }
                UiAction::Password(task) => lock_screen::open(task),
            }
        }

        // 3. Cooperative bare-metal LLM inference step across physical P-cores
        let mut force_render = input_triggered_render;
        if let Some(sess) = session.as_mut()
            && sess.is_busy()
        {
            if active_api.is_none() && input::take_live_cancel() {
                sess.stop();
                let mut s = shared.borrow_mut();
                s.phase = SessionPhase::Idle;
                s.notify();
                force_render = true;
            } else if let Some(ref api) = active_api
                && !net::is_api_conn_alive(api.conn_idx)
            {
                sess.stop();
                active_api = None;
            }
        } else {
            input::clear_live_cancel();
        }
        if let Some(sess) = session.as_mut()
            && sess.is_busy()
        {
            vram_arbiter::set_llm_compute_busy(true);
            let mut step = sess.step();
            vram_arbiter::set_llm_compute_busy(false);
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
                if let Some(ref piece) = step.piece {
                    api.raw_text.push_str(piece);
                }
                if !api.stop.is_empty() {
                    let mut earliest: Option<usize> = None;
                    for seq in &api.stop {
                        if let Some(p) = api.raw_text.find(seq.as_str()) {
                            earliest = Some(earliest.map_or(p, |cur| cur.min(p)));
                        }
                    }
                    if let Some(cut) = earliest {
                        api.raw_text.truncate(cut);
                        sess.stop_for_sequence();
                        step.finished = true;
                    }
                }
                if api.stream && !step.finished {
                    let max_hold = api
                        .stop
                        .iter()
                        .map(|s| s.len().saturating_sub(1))
                        .max()
                        .unwrap_or(0)
                        .max(if api.external_tools { 12 } else { 0 });
                    let hold_inline = if api.external_tools {
                        api.raw_text[api.emitted_bytes..]
                            .find("<tool_call>")
                            .map(|rel| api.emitted_bytes + rel)
                    } else {
                        None
                    };
                    let mut safe_end = hold_inline
                        .unwrap_or_else(|| api.raw_text.len().saturating_sub(max_hold));
                    while safe_end > api.emitted_bytes && !api.raw_text.is_char_boundary(safe_end) {
                        safe_end -= 1;
                    }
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
            s.perf = sess.metrics;
            if let Some(text) = step.piece {
                kprint!("{}", text);
                if let Some(last) = s.messages.last_mut()
                    && !last.is_user
                {
                    last.text.push_str(&text);
                    last.meta = format!(
                        "{} tok  |  {}.{} tok/s  |  {}.{} GB/s",
                        sess.metrics.tokens_generated,
                        sess.metrics.last_tok_per_sec_x10 / 10,
                        sess.metrics.last_tok_per_sec_x10 % 10,
                        sess.metrics.last_gb_per_sec_x10 / 10,
                        sess.metrics.last_gb_per_sec_x10 % 10,
                    );
                }
                s.request_scroll_to_bottom(false);
            } else if sess.is_hidden_thinking()
                && let Some(last) = s.messages.last_mut()
                && !last.is_user
                && last.text.is_empty()
            {
                last.meta = format!("checking tools... ({} tok)", sess.metrics.tokens_generated);
            }
            if step.finished {
                kprintln!("");
                if let Some(last) = s.messages.last_mut()
                    && !last.is_user
                {
                    last.meta = format!(
                        "{} tok  |  {}.{} tok/s  |  {}.{} GB/s  |  TTFT {}ms",
                        sess.metrics.tokens_generated,
                        sess.metrics.last_tok_per_sec_x10 / 10,
                        sess.metrics.last_tok_per_sec_x10 % 10,
                        sess.metrics.last_gb_per_sec_x10 / 10,
                        sess.metrics.last_gb_per_sec_x10 % 10,
                        sess.metrics.last_ttft_ms
                    );
                    if let Some(mut api) = active_api.take() {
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
                            let (vis_tail, extra_calls) = if api.external_tools {
                                openai::extract_inline_tool_calls(
                                    tail,
                                    api.req_seq,
                                    api.tool_calls.len(),
                                )
                            } else {
                                (String::from(tail), Vec::new())
                            };
                            if !vis_tail.is_empty() {
                                let ev = openai::format_sse_content_chunk(
                                    &api.req_id,
                                    api.created,
                                    &api.model,
                                    &vis_tail,
                                );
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
                            let (vis, extra_calls) = if api.external_tools {
                                openai::extract_inline_tool_calls(
                                    &api.raw_text,
                                    api.req_seq,
                                    api.tool_calls.len(),
                                )
                            } else {
                                (api.raw_text.clone(), Vec::new())
                            };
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
                            );
                            net::finish_api_json(api.conn_idx, &body);
                        }
                    }
                }
                s.request_scroll_to_bottom(false);
                s.thermal_pill = power::format_header_pill();
                s.notify();
                force_render = true;
            } else {
                let chat_win = &s.desktop.windows[desktop::AppId::Chat.index()];
                let chat_visible =
                    chat_win.open && !chat_win.minimized && chat_win.workspace == s.desktop.active_ws;
                let cadence_ns = if active_api.is_some() && !chat_visible {
                    250_000_000
                } else {
                    66_000_000
                };
                if now.saturating_sub(last_stream_render_ns) >= cadence_ns || input::has_pending() {
                    // Throttle streaming UI redraws (~15 Hz interactive, ~4 Hz headless API)
                    // and record timestamp AFTER render so desktop painting never stalls GPU decode.
                    let clk = local_time::clock_text();
                    if s.desktop.clock_text != clk {
                        s.desktop.clock_text = clk;
                    }
                    s.desktop.gpu = gpu_bridge::desktop_status();
                    let _ = s.desktop.expire_toast(now);
                    s.thermal_pill = power::format_header_pill();
                    s.notify();
                    force_render = true;
                }
            }
        } else {
            // Caret blink + clock & GPU status sync every 550ms while idle
            let now = cpu::now_nanos();
            if now.saturating_sub(last_blink_ns) >= 550_000_000 {
                last_blink_ns = now;
                let clk = local_time::clock_text();
                let gr = nvgpu::is_ready();
                let mut s = shared.borrow_mut();
                let mut changed = false;
                if s.desktop.clock_text != clk {
                    s.desktop.clock_text = clk;
                    changed = true;
                }
                let gpu = gpu_bridge::desktop_status();
                let next_gpu_status = effective_gpu_status(gr, gpu);
                if s.desktop.gpu != gpu {
                    s.desktop.gpu = gpu;
                    changed = true;
                }
                if s.gpu_ready != gr || s.gpu_status != next_gpu_status {
                    apply_session_summary(&mut s.sys, session.as_ref());
                    s.gpu_ready = gr;
                    s.gpu_status = next_gpu_status;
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

        force_render |= links::poll(&shared) | intents::poll_kept_opens(&shared);
        force_render |= open_wait::poll(&shared) | notices::poll(&shared);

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
            let prev_notice = s.wifi.notice.clone();
            let toast = s.wifi.notice.reconcile(live.as_live_status());
            let notice_changed = s.wifi.notice != prev_notice;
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
            Some(Event::PowerButton) if !lock_screen::is_shown() => {
                shared.borrow_mut().actions.push(UiAction::AskEnd(Goal::PowerOff));
            }
            Some(Event::PowerButton | Event::SleepButton | Event::Lid) | None => {}
        }
        let looks_at_brightness = shared.borrow().desktop.power_menu_open || brightness_key.is_some();
        let new_brightness = brightness::poll(cpu::now_nanos(), looks_at_brightness, dark);
        // The first press waits until the GPU has told its brightness.
        if let Some(percent) = brightness_key.and_then(brightness::step) {
            brightness_key = None;
            let mut s = shared.borrow_mut();
            s.desktop.show_toast(format!("Brightness {percent} %"), cpu::now_nanos());
            s.notify();
        }
        if new_brightness {
            shared.borrow_mut().notify();
        }
        if let Some(change) = battery::poll(cpu::now_nanos()) {
            let mut s = shared.borrow_mut();
            if let Some(warning) = change.warning {
                s.desktop.show_toast_for(warning, cpu::now_nanos(), 12_000_000_000);
            }
            s.notify();
        }
        let busy_streaming = session.as_ref().is_some_and(LlmSession::is_busy);
        if power::tick(busy_streaming) {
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
        let watches = hda::is_playing() || vr_host::is_busy() || live_window::has_fullscreen_v2_window();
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
                init_gpu_and_update_ui(&shared, &mut ui, &mut hw_fb, cursor_moved, false);
                trace.mark("gpu");
                continue;
            }
            let archives = if defer_zims {
                None
            } else {
                Some(desktop::KiwixUiState::new(zim::discover(true)))
            };
            trace.mark("archives");
            {
                let mut s = shared.borrow_mut();
                s.ext4_count = startup.ext4;
                s.ntfs_count = startup.ntfs;
                s.usb_hid_count = xhci::hid_device_count();
                s.sys.input_summary = startup.input_summary();
                s.sys.storage_summary = startup.storage_summary(nvme_disks, esp_vols);
                s.sys.audio_summary = startup.audio_summary();
                s.sys.net_summary = net::summary_line();
                s.sys.link = net::desktop_link();
                if startup.models_scanned {
                    s.discovered_models = core::mem::take(&mut startup.models);
                    s.models_scanned = true;
                }
                if let Some(archives) = archives {
                    if s.kiwix.catalog.is_empty() {
                        s.kiwix.selected_archive = archives.selected_archive;
                    }
                    s.kiwix.catalog = archives.catalog;
                }
                startup::Startup::load_root(&mut s);
                local_time::find_zone();
                program_icons::look_again();
                keyboard::find_layouts();
                s.notify();
            }
            deferred = None;
            net::enable_listeners();
            mark_ready(&mut trace, session.is_some());
            watchdog_activity_ns = cpu::now_nanos();
        }

        // Only a completed input pass after startup may certify this boot.
        for surface in live_window::poll_pending_closes(cpu::now_nanos()) {
            // The program can show a question now. The next pass opens the common window for it.
            if live_window::focus_surface(surface) {
                shared.borrow_mut().notify();
            }
        }
        session_end::poll_quits();
        if let Some(goal) = session_end::poll() {
            let how = if goal == Goal::PowerOff { "power off" } else { "reboot" };
            kprintln!("[cranos] Clean teardown and {how}...");
            interactive::checkpoint();
            if session.take().is_some() {
                mem::release_model_arena();
            }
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
        if certify_trial && deferred.is_none() {
            certify_trial = false;
            boot_slots::record_health();
        }
        trace.report(tsc_hz, tsc_source, pci_buses);

        // Hard thermal safety yield only above emergency limits (CPU >= 97 C or GPU >= 91 C).
        if busy_streaming {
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
            && !net::has_pending_tx()
            && !vr_host::is_busy()
            && !svm_uefi::is_running()
            && !saving
            && !xhci::keeps_awake()
            && !nvme::background::ready_before_idle()
        {
            memory_check::turn();
            memory_check::tell(&shared);
            smp::idle_wait_tick();
        }
    }
}
