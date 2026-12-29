use cranpose_services::SystemTheme;

use super::input_route::{InteractiveHost, route_host_input};
use crate::cranpose_host::{CranposeHost, KeyEventType, Modifiers, PointerButton};
use crate::input::KeyCode;
use crate::{ExternalApp, cpu, fb, i2c_hid, input, kprintln, power};
#[cfg(feature = "wgpu-custom")]
use crate::{nvgpu, nvgpu_exec, wgpu_custom, wgpu_host};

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
