use alloc::string::String;

use cranos_runtime::idle::Idle;
use cranos_runtime::kernel_core_loop_hotpath::{
    ScreenControlJsonView, write_json_err_into, write_json_ok_message_into,
    write_screen_control_json_into,
};
use cranos_runtime::kernel_lib_spine_hotpath::join2;
use cranpose_services::SystemTheme;

use crate::cranpose_host::{
    CranposeHost, KeyEventType, Modifiers, PointerButton, WHEEL_PX_PER_NOTCH,
};
#[cfg(feature = "desktop-demo")]
use crate::demo_host;
use crate::input::{InputEvent, KeyCode};
use crate::{
    ExternalApp, cpu, crandesk_app, cranpose_host, fb, i2c_hid, input, keyboard, kprintln, links,
    live_window, lock_screen, net, power, ps2, s3_sleep, shell_ui, smp, vr_host, xhci,
};
#[cfg(feature = "wgpu-custom")]
use crate::{nvgpu, nvgpu_exec, wgpu_custom, wgpu_host};

pub(crate) trait InteractiveHost {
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

pub(crate) enum RoutedInput {
    Consumed(bool),
    WheelConsumed(bool),
    UnhandledKeyDown { key: KeyCode, ctrl: bool, alt: bool },
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn route_host_input<H: InteractiveHost>(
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

pub(crate) fn render_cranpose_frame(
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

pub(crate) fn sync_cover(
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

pub(crate) fn run_sleep_request(
    shared: &shell_ui::Shared,
    idle: &mut Idle,
    fallback_lock_and_blank: bool,
) {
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

pub(crate) fn write_controls_json_into(
    out: &mut String,
    controls: &[cranpose_host::ScreenControl],
) {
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

pub(crate) fn send_json_err(scratch: &mut String, conn_idx: usize, status: &str, err: &str) {
    write_json_err_into(scratch, err);
    net::finish_http_response(conn_idx, status, "application/json", scratch.as_bytes());
}

pub(crate) fn send_json_ok_message(scratch: &mut String, conn_idx: usize, msg: &str) {
    write_json_ok_message_into(scratch, msg);
    net::finish_http_response(conn_idx, "200 OK", "application/json", scratch.as_bytes());
}

pub(crate) fn hold_live_canvas_until_input(hw_fb: &mut fb::Framebuffer) {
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

pub(crate) fn repaint_full_cranpose(
    ui: &mut CranposeHost,
    hw_fb: &mut fb::Framebuffer,
    show_cursor: bool,
) -> bool {
    ui.tick_and_present(cpu::now_nanos(), hw_fb, true, show_cursor)
}

pub(crate) enum ExternalHost {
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

pub(crate) fn run_external_app(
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
