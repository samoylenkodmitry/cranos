use super::super::*;
use super::focus_keys::{set_v2_focus, v2_key};
use crate::desktop::TOP_BAR_H;
use cranos_runtime::focus_contract::{
    GrabDismissOutcome, HostWindowId, PointerButtonCode, TargetedButtonAction, WindowKind,
    decide_targeted_window_button,
};
use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::resolve_blocking_modal_nodes;
use cranos_runtime::live_surface_batch::SmallCopyBatch;
use cranos_runtime::surface::{BUTTON, MOTION, WHEEL};
use cranos_runtime::window_protocol_v2::{CLOSE_REQUEST, POINTER_LEAVE};
use cranpose::prelude::*;

/// Dismisses any grabbing v2 popups (children first) and immediately clears their grab state
/// so the subsequent click reaches underlying windows cleanly.
pub fn dismiss_grabbing_v2_popups(except_host_id: Option<HostWindowId>) -> bool {
    let to_dismiss = {
        let mut st = V2_HOST_WINDOWS.lock();
        let mut ids: SmallCopyBatch<HostWindowId, 16> = SmallCopyBatch::new();
        for w in st.windows.iter_mut().rev() {
            if matches!(w.kind, WindowKind::Popup)
                && w.grab_input
                && Some(w.host_id) != except_host_id
            {
                w.grab_input = false;
                ids.push(w.host_id);
            }
        }
        ids
    };
    let dismissed = !to_dismiss.is_empty();
    to_dismiss.for_each(|hid| {
        let _ = push_v2_event_by_host_id(hid, CLOSE_REQUEST, 0, 0, 0);
    });
    dismissed
}

/// Host-level pre-dispatch filter for physical/synthetic pointer button events.
/// When a grabbing v2 popup is active and the user clicks outside it, this dismisses all
/// grabbing popups and consumes BOTH the press AND its matching release before ANY underlying
/// native Cranpose window or v2 guest window receives the click.
pub fn intercept_grabbing_popup_mouse_button(button: u8, pressed: bool, lx: f32, ly: f32) -> bool {
    let (has_grab, inside_grab) = {
        let st = V2_HOST_WINDOWS.lock();
        let mut any = false;
        let mut inside = false;
        for w in &st.windows {
            if matches!(w.kind, WindowKind::Popup) && w.grab_input {
                any = true;
                let sx = w.rect.x;
                let sy = TOP_BAR_H + w.rect.y;
                if lx >= sx && lx < sx + w.rect.w && ly >= sy && ly < sy + w.rect.h {
                    inside = true;
                }
            }
        }
        (any, inside)
    };
    let outcome =
        GRAB_DISMISS_GATE
            .lock()
            .on_button(button.min(15), pressed, has_grab, inside_grab);
    match outcome {
        GrabDismissOutcome::Dispatch => false,
        GrabDismissOutcome::DismissAndConsumePress => {
            let _ = dismiss_grabbing_v2_popups(None);
            true
        }
        GrabDismissOutcome::ConsumeRelease => true,
    }
}

/// Returns `true` when any v2 popup currently holds an active pointer grab.
pub fn has_grabbing_v2_popup() -> bool {
    V2_HOST_WINDOWS
        .lock()
        .windows
        .iter()
        .any(|w| matches!(w.kind, WindowKind::Popup) && w.grab_input)
}

fn map_v2_targeted_coords(host_id: HostWindowId, local_x: i32, local_y: i32) -> Option<(u32, u32)> {
    let st = V2_HOST_WINDOWS.lock();
    // A headset can still point at a window that went to the dock.
    let w = st
        .windows
        .iter()
        .find(|w| w.host_id == host_id && !w.minimized)?;
    let (vw, vh) = (w.rect.w.max(1.0), w.rect.h.max(1.0));
    let fw = w.frame_geom_w.max(1);
    let fh = w.frame_geom_h.max(1);
    let x = ((local_x.max(0) as f32 * fw as f32 / vw) as u32).min(fw.saturating_sub(1));
    let y = ((local_y.max(0) as f32 * fh as f32 / vh) as u32).min(fh.saturating_sub(1));
    Some((x, y))
}

/// Delivers targeted motion coordinates to v2 window `host_id` (used by CranVR lifted panels).
pub fn pointer_v2_targeted_motion(host_id: HostWindowId, local_x: i32, local_y: i32) {
    if let Some((x, y)) = map_v2_targeted_coords(host_id, local_x, local_y) {
        let _ = push_v2_event_by_host_id(host_id, MOTION, x, y, 0);
    }
}

/// Delivers a targeted pointer button edge to v2 window `host_id`, enforcing the exact same
/// grabbing-popup dismissal and modal-redirection contract as host-level `pointer_v2`.
/// Returns `true` when the button edge was delivered to `host_id`.
pub fn pointer_v2_targeted_button(host_id: HostWindowId, button: u8, pressed: bool) -> bool {
    let (has_grab, target_is_grab, hidden, blocking_modal) = {
        let st = V2_HOST_WINDOWS.lock();
        let any = st
            .windows
            .iter()
            .any(|w| matches!(w.kind, WindowKind::Popup) && w.grab_input);
        let inside = st
            .windows
            .iter()
            .any(|w| w.host_id == host_id && matches!(w.kind, WindowKind::Popup) && w.grab_input);
        let eff = with_v2_focus_nodes(&st.windows, None, |nodes| {
            resolve_blocking_modal_nodes(nodes, host_id)
        });
        let modal = (eff != host_id).then_some(eff);
        let hidden = st
            .windows
            .iter()
            .any(|w| w.host_id == host_id && w.minimized);
        (any, inside, hidden, modal)
    };
    match decide_targeted_window_button(
        &mut GRAB_DISMISS_GATE_VR_TARGETED.lock(),
        host_id,
        button.min(15),
        pressed,
        has_grab,
        target_is_grab,
        hidden,
        blocking_modal,
    ) {
        TargetedButtonAction::DismissGrabbingPopups => {
            let _ = dismiss_grabbing_v2_popups(Some(host_id));
            false
        }
        TargetedButtonAction::ConsumeRelease | TargetedButtonAction::Ignore => false,
        TargetedButtonAction::FocusModal(modal_child) => {
            V2_HOST_WINDOWS.lock().pending_raise = Some(modal_child);
            set_v2_focus(Some(modal_child));
            false
        }
        TargetedButtonAction::DeliverButton {
            host_id,
            linux_code,
            pressed,
            focus_target,
        } => {
            if focus_target {
                set_v2_focus(Some(host_id));
            }
            let _ = push_v2_event_by_host_id(host_id, BUTTON, linux_code, u32::from(pressed), 0);
            true
        }
    }
}

/// Delivers targeted vertical scroll wheel notches to v2 window `host_id`.
pub fn pointer_v2_targeted_wheel(host_id: HostWindowId, scroll_delta: i8) {
    if scroll_delta == 0 || map_v2_targeted_coords(host_id, 0, 0).is_none() {
        return;
    }
    let code = if scroll_delta > 0 { 4 } else { 5 };
    let count = u32::from(scroll_delta.unsigned_abs()).clamp(1, 32);
    let _ = push_v2_event_by_host_id(host_id, WHEEL, code, count, 0);
}

/// Routes a pointer event from Cranpose directly to v2 window `host_id`.
pub fn pointer_v2(host_id: HostWindowId, kind: PointerEventKind, pos: Point, scroll: Point) {
    let mut modal_redirect: Option<HostWindowId> = None;
    let dims = {
        let mut st = V2_HOST_WINDOWS.lock();
        if matches!(
            kind,
            PointerEventKind::Down | PointerEventKind::ButtonDown(_)
        ) {
            let eff = with_v2_focus_nodes(&st.windows, None, |nodes| {
                resolve_blocking_modal_nodes(nodes, host_id)
            });
            if eff != host_id {
                modal_redirect = Some(eff);
                st.pending_raise = Some(eff);
            }
        }
        st.windows.iter().find(|w| w.host_id == host_id).map(|w| {
            let chrome = w.bar();
            (
                w.rect.w.max(1.0),
                (w.rect.h - chrome).max(1.0),
                w.frame_geom_w.max(1),
                w.frame_geom_h.max(1),
            )
        })
    };
    if let Some(modal_child) = modal_redirect {
        set_v2_focus(Some(modal_child));
        return;
    }
    let Some((vw, vh, fw, fh)) = dims else {
        return;
    };
    let btn_bit_pressed = match kind {
        PointerEventKind::Down => Some((0u8, true)),
        PointerEventKind::Up => Some((0u8, false)),
        PointerEventKind::ButtonDown(btn) => Some((
            match btn {
                PointerButton::Primary => 0,
                PointerButton::Secondary => 1,
                PointerButton::Middle => 2,
                PointerButton::Back => 3,
                PointerButton::Forward => 4,
            },
            true,
        )),
        PointerEventKind::ButtonUp(btn) => Some((
            match btn {
                PointerButton::Primary => 0,
                PointerButton::Secondary => 1,
                PointerButton::Middle => 2,
                PointerButton::Back => 3,
                PointerButton::Forward => 4,
            },
            false,
        )),
        _ => None,
    };
    if let Some((btn_bit, pressed)) = btn_bit_pressed {
        let (has_grab, inside_grab) = {
            let st = V2_HOST_WINDOWS.lock();
            let any = st
                .windows
                .iter()
                .any(|w| matches!(w.kind, WindowKind::Popup) && w.grab_input);
            let inside = st.windows.iter().any(|w| {
                w.host_id == host_id && matches!(w.kind, WindowKind::Popup) && w.grab_input
            });
            (any, inside)
        };
        match GRAB_DISMISS_GATE
            .lock()
            .on_button(btn_bit, pressed, has_grab, inside_grab)
        {
            GrabDismissOutcome::DismissAndConsumePress => {
                let _ = dismiss_grabbing_v2_popups(Some(host_id));
                return;
            }
            GrabDismissOutcome::ConsumeRelease => return,
            GrabDismissOutcome::Dispatch => {}
        }
        if pressed {
            set_v2_focus(Some(host_id));
        }
    }
    if matches!(kind, PointerEventKind::Cancel) {
        let _ = push_v2_event_by_host_id(host_id, POINTER_LEAVE, 0, 0, 0);
        return;
    }
    let x = ((pos.x.max(0.0) * fw as f32 / vw) as u32).min(fw.saturating_sub(1));
    let y = ((pos.y.max(0.0) * fh as f32 / vh) as u32).min(fh.saturating_sub(1));
    let button = match kind {
        PointerEventKind::Down => Some((PointerButtonCode::Primary.linux_code(), 1)),
        PointerEventKind::Up => Some((PointerButtonCode::Primary.linux_code(), 0)),
        PointerEventKind::ButtonDown(btn) => Some((pointer_button_linux_code(btn), 1)),
        PointerEventKind::ButtonUp(btn) => Some((pointer_button_linux_code(btn), 0)),
        PointerEventKind::Move | PointerEventKind::Scroll => None,
        _ => return,
    };
    let needs_modifiers = kind == PointerEventKind::Scroll || matches!(button, Some((_, 1)));
    if needs_modifiers && V2_HOST_WINDOWS.lock().focused == Some(host_id) {
        v2_key(host_id, false, |keys| {
            keys.hold(crate::input::held_modifiers(), true)
        });
    }
    let _ = push_v2_event_by_host_id(host_id, MOTION, x, y, 0);
    if kind == PointerEventKind::Scroll {
        for (delta, positive, negative) in [(scroll.y, 4, 5), (scroll.x, 6, 7)] {
            if delta != 0.0 && delta.is_finite() {
                let count = (delta.abs() / crate::cranpose_host::WHEEL_PX_PER_NOTCH).round() as u32;
                let code = if delta > 0.0 { positive } else { negative };
                let _ = push_v2_event_by_host_id(host_id, WHEEL, code, count.clamp(1, 32), 0);
            }
        }
    }
    if let Some((btn_code, pressed)) = button {
        let _ = push_v2_event_by_host_id(host_id, BUTTON, btn_code, pressed, 0);
    }
}
