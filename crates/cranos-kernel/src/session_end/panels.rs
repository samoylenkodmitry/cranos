use alloc::vec::Vec;
use core::sync::atomic::Ordering;

use cranos_runtime::focus_contract::HostWindowId;
use cranos_runtime::session_end::{Area, View};
use cranos_runtime::surface::Binding;

use crate::cpu::now_nanos;
use crate::live_window;
use crate::ui::UiAction;

use super::state::{HAS_QUITS, QUITS, SESSION, SHOW, SILENT, STATE, WINDOWS};

/// The panels with their numbers. A guest has the number of its surface.
pub fn panels() -> Vec<(u64, View)> {
    let now = now_nanos();
    let mut out = Vec::with_capacity(4);
    if let Some(view) = STATE.lock().view(now) {
        out.push((SESSION, view));
    }
    if HAS_QUITS.load(Ordering::Acquire) {
        let quits = QUITS.lock();
        for quit in quits.iter() {
            if let Some(view) = quit.end.view(now) {
                out.push((quit.id, view));
            }
        }
    }
    for (surface, view) in live_window::silent_programs() {
        out.push((SILENT | surface, view));
    }
    out
}

/// Brings the next program of a panel to the front that waits for the person.
pub fn show(panel: u64) {
    let next = if panel == SESSION {
        STATE.lock().show_next()
    } else {
        let mut quits = QUITS.lock();
        quits
            .iter_mut()
            .find(|quit| quit.id == panel)
            .and_then(|quit| quit.end.show_next())
    };
    if next.is_some() {
        *SHOW.lock() = next;
    }
}

/// The action that brings a program with a question to the front.
pub fn take_show() -> Option<UiAction> {
    let id = SHOW.lock().take()?;
    let (binding, window) = window_of(id)?;
    let launch = QUITS
        .lock()
        .iter()
        .find(|quit| quit.id == id)
        .and_then(|quit| quit.one_of)
        .map(|(_, launch)| launch);
    Some(window.map_or(
        UiAction::ShowGuest {
            binding,
            launch,
            dock: false,
        },
        UiAction::FocusV2Window,
    ))
}

fn window_of(id: u64) -> Option<(Binding, Option<HostWindowId>)> {
    if id == WINDOWS {
        let (guest, _, _) = live_window::fixed_mode_guest()?;
        return Some((guest, live_window::front_window(guest, None)));
    }
    let one_of = QUITS
        .lock()
        .iter()
        .find(|quit| quit.id == id)
        .and_then(|quit| quit.one_of);
    let (guest, launch) = match one_of {
        Some((guest, launch)) => (guest, Some(launch)),
        None => (
            live_window::running()
                .into_iter()
                .find(|guest| guest.id.surface == id)?
                .id,
            None,
        ),
    };
    Some((guest, live_window::front_window(guest, launch)))
}

/// The place of the window with the question. `common`: the place of the common window.
pub fn question_place(common: Option<Area>) -> Option<Area> {
    let front = STATE.lock().front();
    let front = front.or_else(|| QUITS.lock().iter().find_map(|quit| quit.end.front()))?;
    let Some(window) = window_of(front)?.1 else {
        return common;
    };
    live_window::window_place(window).map(|[x, y, w, h]| Area { x, y, w, h })
}
