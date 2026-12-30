use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::ui_frame_hotpath::{
    workspace_number_str, write_keyboard_pill_into, write_percent_into, write_workspace_label_into,
};
use cranos_shell::icons::Symbol;
use cranos_shell::shell::{BarSymbol, BarText};
use cranos_shell::theme::palette;
use cranpose::prelude::*;

use super::super::chrome::{Shared, act, change, open_settings};
use super::indicators::{TrayIcon, battery_look, link_symbol, model_activity};
use crate::desktop::AppId;
use crate::gpu_status::GpuStatus;
use crate::system_ui::SystemTab;
use crate::ui::UiAction;

#[composable(no_skip)]
fn status_pill(
    tag: &str,
    name: &str,
    symbol: Symbol,
    tint: Option<Color>,
    value: String,
    open: bool,
    run: impl Fn() + 'static,
) {
    BarSymbol(
        tag.into(),
        name.into(),
        symbol,
        tint,
        value,
        open,
        false,
        run,
    );
}

#[composable(no_skip)]
pub(super) fn BarStatus(shared: &Shared) {
    let p = palette();
    let s = shared.borrow();
    if let Some(activity) = model_activity(&s) {
        status_pill(
            "bar:model",
            "AI model",
            Symbol::Pulse,
            Some(p.teal),
            activity,
            false,
            act(shared, UiAction::WinOpen(AppId::Chat)),
        );
    }
    let gpu = s.desktop.gpu;
    if !matches!(gpu, GpuStatus::Idle | GpuStatus::Native) {
        let tint = match gpu {
            GpuStatus::Failed | GpuStatus::Quarantined => Some(p.red),
            GpuStatus::Starting | GpuStatus::Stopping => Some(p.orange),
            _ => None,
        };
        status_pill(
            "bar:gpu",
            "GPU",
            Symbol::Chip,
            tint,
            gpu.label(),
            false,
            act(shared, UiAction::WinOpen(AppId::Models)),
        );
    }
    if s.airgap_mode {
        status_pill(
            "bar:airgap",
            "Air gap",
            Symbol::Lock,
            Some(p.orange),
            String::from("Air gap"),
            false,
            open_settings(shared, SystemTab::Network),
        );
    }
    for tray in cranpose::menu_host::trays() {
        TrayIcon(tray, s.desktop.open_tray_id, shared);
    }

    let clip = crate::clipboard::ui_snapshot(crate::live_window::active_binding());
    let (tint, value) = if clip.focused_needs_approval {
        (Some(p.orange), String::from("Approve"))
    } else {
        (None, String::new())
    };
    let toggle_clip = {
        let shared = Rc::clone(shared);
        move || {
            let mut s = shared.borrow_mut();
            s.desktop.toggle_clipboard();
            s.notify();
        }
    };
    let open = s.desktop.clipboard_open;
    status_pill(
        "bar:clipboard",
        "Clipboard",
        Symbol::Clipboard,
        tint,
        value,
        open,
        toggle_clip,
    );

    let open = s.desktop.notices.open;
    let value = crate::notices::unseen(&s.desktop);
    status_pill(
        "bar:notices",
        "Messages",
        Symbol::Bell,
        None,
        value,
        open,
        change(shared, move |d| crate::notices::toggle(d, open)),
    );

    let audio = crate::audio::config();
    let muted = audio.muted || audio.volume_pct == 0;
    let symbol = if muted {
        Symbol::SpeakerOff
    } else {
        Symbol::Speaker
    };
    status_pill(
        "bar:sound",
        "Sound",
        symbol,
        None,
        String::new(),
        false,
        open_settings(shared, SystemTab::Audio),
    );

    if !s.airgap_mode {
        let symbol = link_symbol(s.sys.link.as_ref());
        status_pill(
            "bar:network",
            "Network",
            symbol,
            None,
            String::new(),
            false,
            open_settings(shared, SystemTab::Network),
        );
    }

    // The keyboards of CranOS have no light for Caps Lock, so the item shows it.
    let keyboard = s.desktop.keyboard;
    if keyboard.can_switch || keyboard.caps_lock {
        let mut name = String::with_capacity(24 + keyboard.layout.name().len());
        let mut value = String::with_capacity(12);
        if write_keyboard_pill_into(
            &mut name,
            &mut value,
            keyboard.layout.name(),
            keyboard.layout.short(),
            keyboard.can_switch,
            keyboard.caps_lock,
        ) {
            status_pill(
                "bar:keyboard",
                &name,
                Symbol::Keyboard,
                None,
                value,
                false,
                crate::input::next_layout,
            );
        }
    }

    let ws = s.desktop.active_ws;
    let ws_label = match workspace_number_str(ws) {
        Some(static_s) => String::from(static_s),
        None => {
            let mut buf = String::with_capacity(4);
            write_workspace_label_into(&mut buf, ws);
            buf
        }
    };
    status_pill(
        "bar:workspace",
        "Desktop",
        Symbol::Desktop,
        None,
        ws_label,
        false,
        act(shared, UiAction::SwitchWorkspace(1 - ws)),
    );

    let open = s.desktop.power_menu_open;
    if let Some((supply, Some(battery))) =
        crate::battery::supply().map(|supply| (supply, supply.battery))
    {
        let (symbol, tint) = battery_look(supply, &battery);
        let mut pct = String::with_capacity(8);
        write_percent_into(&mut pct, u64::from(battery.percent));
        status_pill(
            "bar:battery",
            "Battery",
            symbol,
            tint,
            pct,
            open,
            change(shared, move |d| d.power_menu_open = !open),
        );
    }
    status_pill(
        "bar:control",
        "Control Center",
        Symbol::Controls,
        None,
        String::new(),
        open,
        change(shared, move |d| d.power_menu_open = !open),
    );
    let open = s.desktop.calendar.is_some();
    let show = change(shared, move |d| {
        d.calendar = crate::local_time::now()
            .filter(|_| !open)
            .map(|now| now.month());
    });
    BarText(
        "bar:clock".into(),
        s.desktop.clock_text.clone(),
        false,
        open,
        false,
        show,
    );
}
