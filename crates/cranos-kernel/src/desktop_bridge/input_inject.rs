use cranos_runtime::host_desktop::{
    BridgeStatus, HostInputAction, MAX_KEY_TEXT_BYTES, MOD_ALT, MOD_CTRL, MOD_SHIFT, WindowIdentity,
};
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::{CranvrKeySpec, map_cranvr_keycode_spec};

use crate::desktop::AppId;
use crate::input::{self, InputEvent, KeyCode};
use crate::live_window;
use crate::ui::UiAction;

use super::state::{BRIDGE, PendingBridgeAction};

pub(super) fn emit_input_actions(actions: &[HostInputAction]) {
    if crate::lock_screen::is_shown() {
        return;
    }
    for &action in actions {
        match action {
            HostInputAction::MouseAbs { x, y } => {
                input::push(InputEvent::MouseAbs { x, y });
            }
            HostInputAction::MouseButton { button, pressed } => {
                input::push(InputEvent::MouseButton { button, pressed });
            }
            HostInputAction::MouseWheel { delta } => {
                input::push(InputEvent::MouseWheel { delta });
            }
            HostInputAction::Modifiers {
                shift,
                ctrl,
                alt,
                meta,
            } => {
                input::push(InputEvent::ModifiersChanged {
                    shift,
                    ctrl,
                    alt,
                    meta,
                });
            }
            HostInputAction::WindowPointerMotion {
                identity,
                local_x,
                local_y,
                ..
            } => {
                if let WindowIdentity::HostWindow(host_id) = identity {
                    live_window::pointer_v2_targeted_motion(host_id, local_x, local_y);
                }
            }
            HostInputAction::WindowPointerButton {
                identity,
                button,
                pressed,
                ..
            } => {
                if let WindowIdentity::HostWindow(host_id) = identity
                    && live_window::pointer_v2_targeted_button(host_id, button, pressed)
                    && pressed
                {
                    BRIDGE
                        .lock()
                        .push_pending(PendingBridgeAction::Ui(UiAction::WinOpen(AppId::Guest)));
                }
            }
            HostInputAction::WindowPointerWheel {
                identity,
                scroll_delta,
                ..
            } => {
                if let WindowIdentity::HostWindow(host_id) = identity {
                    live_window::pointer_v2_targeted_wheel(host_id, scroll_delta);
                }
            }
        }
    }
}

/// Injects targeted pointer input directly into a generation-checked lifted VR window panel
/// (`WindowIdentity::HostWindow`), bypassing global screen coordinates so overlapping siblings
/// cannot hijack input and stale layout generations are rejected cleanly.
pub fn inject_window_pointer(
    grant_id: u64,
    window_id: u32,
    layout_gen: u64,
    u: f32,
    v: f32,
    buttons: u8,
    scroll_y: f32,
) -> Result<(), BridgeStatus> {
    let actions = {
        let mut st = BRIDGE.lock();
        let res = st
            .policy
            .inject_window_pointer(grant_id, window_id, layout_gen, u, v, buttons, scroll_y);
        if res == Err(BridgeStatus::Denied) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
        }
        let actions = res?;
        st.mouse_packets = st.mouse_packets.wrapping_add(1);
        for action in &actions {
            if let HostInputAction::WindowPointerButton { pressed, .. } = *action {
                if pressed {
                    st.mouse_button_downs = st.mouse_button_downs.wrapping_add(1);
                } else {
                    st.mouse_button_ups = st.mouse_button_ups.wrapping_add(1);
                }
            }
        }
        actions
    };
    emit_input_actions(&actions);
    Ok(())
}

/// Releases any held targeted-window pointer buttons for `window_id` when a VR ray leaves the panel.
pub fn release_window_pointer(grant_id: u64, window_id: u32) -> Result<(), BridgeStatus> {
    let actions = {
        let mut st = BRIDGE.lock();
        let res = st.policy.release_window_pointer(grant_id, window_id);
        if res == Err(BridgeStatus::Denied) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
        }
        let actions = res?;
        for action in &actions {
            if let HostInputAction::WindowPointerButton { pressed: false, .. } = *action {
                st.mouse_button_ups = st.mouse_button_ups.wrapping_add(1);
            }
        }
        actions
    };
    emit_input_actions(&actions);
    Ok(())
}

/// Injects normalized VR pointer coordinates, button mask, and vertical scroll into CranOS.
pub fn inject_mouse(
    grant_id: u64,
    hit: bool,
    u: f32,
    v: f32,
    buttons: u8,
    scroll_y: f32,
) -> Result<(), BridgeStatus> {
    let actions = {
        let mut st = BRIDGE.lock();
        let res = st
            .policy
            .inject_mouse(grant_id, hit, u, v, buttons, scroll_y);
        if res == Err(BridgeStatus::Denied) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
        }
        let actions = res?;
        st.mouse_packets = st.mouse_packets.wrapping_add(1);
        st.last_buttons = if hit { buttons } else { 0 };
        for action in &actions {
            if let HostInputAction::MouseButton { pressed, .. } = *action {
                if pressed {
                    st.mouse_button_downs = st.mouse_button_downs.wrapping_add(1);
                } else {
                    st.mouse_button_ups = st.mouse_button_ups.wrapping_add(1);
                }
            }
        }
        actions
    };
    emit_input_actions(&actions);
    Ok(())
}

/// Injects Unicode text into the focused CranOS desktop window.
pub fn inject_key_text(grant_id: u64, text: &str) -> Result<(), BridgeStatus> {
    if text.is_empty() || text.len() > MAX_KEY_TEXT_BYTES {
        return Err(BridgeStatus::Invalid);
    }
    {
        let mut st = BRIDGE.lock();
        if !st.grants(grant_id) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
            return Err(BridgeStatus::Denied);
        }
    }
    input::push_text(text, |ch| char_to_keycode(ch).map(|key| (key, false)))
        .map_err(|_| BridgeStatus::BufferTooSmall)
}

/// Injects a physical CranVR `KeyCode` tap (`0..=72`) with modifier bitmask into CranOS.
pub fn inject_key(grant_id: u64, code: u16, modifiers: u8) -> Result<(), BridgeStatus> {
    let mod_action = {
        let mut st = BRIDGE.lock();
        let res = st.policy.set_modifiers(grant_id, modifiers);
        if res == Err(BridgeStatus::Denied) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
        }
        res?
    };
    if let Some(a) = mod_action {
        emit_input_actions(&[a]);
    }
    if crate::lock_screen::is_shown() {
        return Err(BridgeStatus::Denied);
    }
    let shift = modifiers & MOD_SHIFT != 0;
    let ctrl = modifiers & MOD_CTRL != 0;
    let alt = modifiers & MOD_ALT != 0;
    if let Some(key) = map_cranvr_keycode(code, shift) {
        input::push(InputEvent::KeyDown {
            key,
            shift,
            ctrl,
            alt,
        });
        input::push(InputEvent::KeyUp { key });
    }
    if modifiers != 0
        && let Ok(Some(clear)) = BRIDGE.lock().policy.set_modifiers(grant_id, 0)
    {
        emit_input_actions(&[clear]);
    }
    Ok(())
}

/// Releases all held mouse buttons and modifier keys for `grant_id`.
pub fn release_inputs(grant_id: u64) -> Result<(), BridgeStatus> {
    let actions = {
        let mut st = BRIDGE.lock();
        let res = st.policy.release_inputs(grant_id);
        if res == Err(BridgeStatus::Denied) {
            st.denied_calls = st.denied_calls.wrapping_add(1);
        }
        let actions = res?;
        st.last_buttons = 0;
        for action in &actions {
            if let HostInputAction::MouseButton { pressed: false, .. } = *action {
                st.mouse_button_ups = st.mouse_button_ups.wrapping_add(1);
            }
        }
        actions
    };
    emit_input_actions(&actions);
    Ok(())
}

fn char_to_keycode(ch: char) -> Option<KeyCode> {
    match ch {
        '\n' | '\r' => Some(KeyCode::Enter),
        '\t' => Some(KeyCode::Tab),
        '\x08' => Some(KeyCode::Backspace),
        '\x7f' => Some(KeyCode::Delete),
        c if !c.is_control() => Some(KeyCode::Char(c)),
        _ => None,
    }
}

fn map_cranvr_keycode(code: u16, shift: bool) -> Option<KeyCode> {
    Some(match map_cranvr_keycode_spec(code, shift)? {
        CranvrKeySpec::Char(c) => KeyCode::Char(c),
        CranvrKeySpec::Enter => KeyCode::Enter,
        CranvrKeySpec::Tab => KeyCode::Tab,
        CranvrKeySpec::Backspace => KeyCode::Backspace,
        CranvrKeySpec::Delete => KeyCode::Delete,
        CranvrKeySpec::Escape => KeyCode::Escape,
        CranvrKeySpec::Left => KeyCode::Left,
        CranvrKeySpec::Right => KeyCode::Right,
        CranvrKeySpec::Up => KeyCode::Up,
        CranvrKeySpec::Down => KeyCode::Down,
        CranvrKeySpec::Home => KeyCode::Home,
        CranvrKeySpec::End => KeyCode::End,
        CranvrKeySpec::PageUp => KeyCode::PageUp,
        CranvrKeySpec::PageDown => KeyCode::PageDown,
        CranvrKeySpec::Func(n) => match n {
            1 => KeyCode::F1,
            2 => KeyCode::F2,
            3 => KeyCode::F3,
            4 => KeyCode::F4,
            5 => KeyCode::F5,
            6 => KeyCode::F6,
            7 => KeyCode::F7,
            8 => KeyCode::F8,
            9 => KeyCode::F9,
            10 => KeyCode::F10,
            11 => KeyCode::F11,
            12 => KeyCode::F12,
            13 => KeyCode::F13,
            _ => return None,
        },
        CranvrKeySpec::PrintScreen => KeyCode::PrintScreen,
    })
}
