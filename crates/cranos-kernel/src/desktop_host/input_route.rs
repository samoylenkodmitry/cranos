use crate::cranpose_host::{
    CranposeHost, KeyEventType, Modifiers, PointerButton, WHEEL_PX_PER_NOTCH,
};
#[cfg(feature = "desktop-demo")]
use crate::demo_host;
use crate::input::{InputEvent, KeyCode};
#[cfg(feature = "wgpu-custom")]
use crate::wgpu_host;
use crate::{cpu, fb, input, links};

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
