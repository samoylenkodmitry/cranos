use crate::cpu;
use crate::live_window::{wake_guests, windows};
use cranos_runtime::focus_contract::PointerButtonCode;
use cranos_runtime::surface::{BUTTON, Binding, MOTION, WHEEL};
use cranpose::prelude::*;

pub(in crate::live_window) fn pointer(
    id: Binding,
    kind: PointerEventKind,
    pos: Point,
    scroll: Point,
) {
    let mut slot = windows();
    if slot.menu {
        return;
    }
    let Some(w) = slot.common_mut().filter(|w| w.channel.id == id) else {
        return;
    };
    if id.instance == 0 {
        return;
    }
    let (vw, vh) = w.viewport;
    let (fw, fh) = w.size;
    if vw == 0 || vh == 0 || fw == 0 || fh == 0 {
        return;
    }
    let (x, y) = if w.fixed_mode {
        let Some(mapped) =
            cranos_runtime::win_platform::map_viewport_to_guest(pos.x, pos.y, vw, vh, fw, fh)
        else {
            return;
        };
        mapped
    } else {
        (
            ((pos.x * fw as f32 / vw as f32) as u32).min(fw - 1),
            ((pos.y * fh as f32 / vh as f32) as u32).min(fh - 1),
        )
    };
    let now = cpu::now_nanos();
    const TRACKED_BUTTONS: [u32; 5] = [
        PointerButtonCode::Primary.linux_code(),
        PointerButtonCode::Secondary.linux_code(),
        PointerButtonCode::Middle.linux_code(),
        PointerButtonCode::Back.linux_code(),
        PointerButtonCode::Forward.linux_code(),
    ];
    let mut release_all_mask = 0u8;
    let button = match kind {
        PointerEventKind::Down => {
            w.pressed_buttons |= 1 << 0;
            Some((PointerButtonCode::Primary.linux_code(), 1))
        }
        PointerEventKind::Up => {
            w.pressed_buttons &= !(1 << 0);
            Some((PointerButtonCode::Primary.linux_code(), 0))
        }
        PointerEventKind::Cancel => {
            release_all_mask = if w.pressed_buttons != 0 {
                core::mem::take(&mut w.pressed_buttons)
            } else {
                1 << 0
            };
            None
        }
        PointerEventKind::ButtonDown(btn) => {
            let code = pointer_button_linux_code(btn);
            if let Some(bit) = TRACKED_BUTTONS.iter().position(|&c| c == code) {
                w.pressed_buttons |= 1 << bit;
            }
            Some((code, 1))
        }
        PointerEventKind::ButtonUp(btn) => {
            let code = pointer_button_linux_code(btn);
            if let Some(bit) = TRACKED_BUTTONS.iter().position(|&c| c == code) {
                w.pressed_buttons &= !(1 << bit);
            }
            Some((code, 0))
        }
        PointerEventKind::Move | PointerEventKind::Scroll => None,
        _ => return,
    };
    if kind == PointerEventKind::Scroll || matches!(button, Some((_, 1))) {
        w.hold_modifiers(true);
    }
    w.channel.push(id, MOTION, x, y, now);
    if kind == PointerEventKind::Scroll {
        // X11 uses discrete up/down/left/right wheel button pairs.
        for (delta, positive, negative) in [(scroll.y, 4, 5), (scroll.x, 6, 7)] {
            if delta != 0.0 && delta.is_finite() {
                let count = (delta.abs() / crate::cranpose_host::WHEEL_PX_PER_NOTCH).round() as u32;
                let code = if delta > 0.0 { positive } else { negative };
                w.channel.push(id, WHEEL, code, count.clamp(1, 32), now);
            }
        }
    }
    if release_all_mask != 0 {
        for (bit, &code) in TRACKED_BUTTONS.iter().enumerate() {
            if (release_all_mask & (1 << bit)) != 0 {
                w.channel.push(id, BUTTON, code, 0, now);
            }
        }
    } else if let Some((btn_code, pressed)) = button {
        if pressed != 0 {
            w.note_person(None);
        }
        w.channel.push(id, BUTTON, btn_code, pressed, now);
    }
    drop(slot);
    wake_guests();
}

pub(in crate::live_window) fn pointer_button_linux_code(
    btn: cranpose_foundation::PointerButton,
) -> u32 {
    match btn {
        cranpose_foundation::PointerButton::Primary => PointerButtonCode::Primary.linux_code(),
        cranpose_foundation::PointerButton::Secondary => PointerButtonCode::Secondary.linux_code(),
        cranpose_foundation::PointerButton::Middle => PointerButtonCode::Middle.linux_code(),
        cranpose_foundation::PointerButton::Back => PointerButtonCode::Back.linux_code(),
        cranpose_foundation::PointerButton::Forward => PointerButtonCode::Forward.linux_code(),
    }
}
