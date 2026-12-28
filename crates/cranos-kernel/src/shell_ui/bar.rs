//! Top menu bar titles, status pills, and host system-tray icons.

use alloc::borrow::Cow;
use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::battery::{self, Battery, Flow, Supply};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::shell_battery_level_index;
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    ShellBarSlotBuf, ShellBarSlotEntry, ShellBarSlotKind, shell_bar_slot_static_tag,
    shell_bar_title_cow, write_shell_bar_slot_tag_into,
};
use cranos_runtime::ui_frame_hotpath::{
    ModelActivityKind, workspace_number_str, write_keyboard_pill_into, write_model_activity_into,
    write_percent_into, write_prefixed_u64_into, write_workspace_label_into,
};
use cranos_shell::icons::Symbol;
use cranos_shell::shell::{self as parts, BarSymbol, BarText};
use cranos_shell::theme::{metric, palette, radius, space};
use cranos_ui_host::shell_model::{BAR_PAD, bar_menu_for_slot_kind};
use cranpose::prelude::*;

use super::chrome::{Front, Shared, act, change, open_settings};
use crate::desktop::{AppId, DesktopState, TOP_BAR_H};
use crate::llm_session::SessionPhase;
use crate::system_ui::SystemTab;
use crate::ui::{UiAction, UiHandle, UiShared};

pub(super) fn bar_slots(s: &UiShared, front: &Front<'_>) -> ShellBarSlotBuf {
    let mut slots = ShellBarSlotBuf::new();
    let mut x = BAR_PAD;
    slots.push_static(ShellBarSlotKind::System, "", x);
    x += parts::BAR_SYMBOL_W;
    let app_label: Cow<'static, str> = match front {
        Front::Desktop => Cow::Borrowed("Desktop"),
        Front::Builtin(id) if *id != AppId::Guest => {
            match shell_bar_title_cow(Cow::Borrowed(id.name()), 32) {
                Cow::Borrowed(static_name) => Cow::Borrowed(static_name),
                Cow::Owned(owned) => Cow::Owned(owned),
            }
        }
        _ => Cow::Owned(shell_bar_title_cow(front.name_cow(), 32).into_owned()),
    };
    let app_w = parts::bar_text_width(&app_label, true);
    slots.push(ShellBarSlotEntry {
        kind: ShellBarSlotKind::App,
        label: app_label,
        x,
    });
    x += app_w;
    let guest = matches!(front, Front::Guest(..) | Front::Builtin(AppId::Guest));
    if !guest
        && let Some(state) = s.desktop.active_native_window
        && let Some(bar) = cranpose::menu_host::menu_bars()
            .into_iter()
            .find(|b| b.window == Some(state))
    {
        for (index, menu) in bar.menus.iter().enumerate() {
            if let Ok(index) = u32::try_from(index) {
                let w = parts::bar_text_width(&menu.title, false);
                slots.push(ShellBarSlotEntry {
                    kind: ShellBarSlotKind::Host {
                        owner: bar.owner,
                        index,
                    },
                    label: Cow::Owned(menu.title.clone()),
                    x,
                });
                x += w;
            }
        }
    }
    if guest && crate::live_window::container_info(front.guest_window()).is_some() {
        let w = parts::bar_text_width("Container", false);
        slots.push_static(ShellBarSlotKind::Container, "Container", x);
        x += w;
    }
    slots.push_static(ShellBarSlotKind::Window, "Window", x);
    slots
}

pub(super) fn slot_is_open(d: &DesktopState, kind: ShellBarSlotKind) -> bool {
    match kind {
        ShellBarSlotKind::Host { owner, index } => matches!(
            d.open_menubar_menu,
            Some((o, i, focus, _)) if o == owner && i == index as usize && focus == d.focus_gen
        ),
        other => d.bar_menu == bar_menu_for_slot_kind(other),
    }
}

fn toggle_slot(shared: &Shared, kind: ShellBarSlotKind) {
    let mut s = shared.borrow_mut();
    let open = slot_is_open(&s.desktop, kind);
    s.desktop.close_popovers();
    if !open {
        match kind {
            ShellBarSlotKind::Host { owner, index } => {
                let focus = s.desktop.focus_gen;
                let revision = cranpose::menu_host::revision();
                s.desktop.open_menubar_menu = Some((owner, index as usize, focus, revision));
            }
            other => s.desktop.bar_menu = bar_menu_for_slot_kind(other),
        }
    }
    s.notify();
}

pub(super) fn model_activity(s: &UiShared) -> Option<String> {
    let kind = if let Some(load) = &s.loading_progress {
        ModelActivityKind::Loading {
            done_bytes: load.done_bytes,
            total_bytes: load.total_bytes,
        }
    } else {
        match s.phase {
            SessionPhase::Idle => return None,
            _ if s.llm_gpu_cooling => ModelActivityKind::Cooling,
            SessionPhase::Prefilling {
                done,
                total,
                is_tool: true,
                ..
            } => ModelActivityKind::ToolPrefill { done, total },
            SessionPhase::Prefilling { done, total, .. } if s.llm_waiting_busy_cores => {
                ModelActivityKind::ReadingBusy { done, total }
            }
            SessionPhase::Prefilling { done, total, .. } => {
                ModelActivityKind::Reading { done, total }
            }
            SessionPhase::Generating if s.llm_waiting_busy_cores => ModelActivityKind::WritingBusy,
            SessionPhase::Generating if s.perf.last_tok_per_sec_x10 > 0 => {
                ModelActivityKind::WritingRate {
                    tok_per_sec_x10: s.perf.last_tok_per_sec_x10,
                }
            }
            SessionPhase::Generating => ModelActivityKind::Writing,
        }
    };
    let mut out = String::with_capacity(48);
    write_model_activity_into(&mut out, kind);
    Some(out)
}

/// Menu bar: menus of the front program at the left, state of the system at the right.
#[composable]
pub fn MenuBar(rev: u64, handle: UiHandle) {
    let _ = rev;
    let p = palette();
    let left = Rc::clone(&handle.0);
    let right = handle.0;
    Box(
        Modifier::empty()
            .fill_max_width()
            .height(TOP_BAR_H)
            .background(p.menu_bar),
        BoxSpec::default(),
        move || {
            let shared = Rc::clone(&left);
            Row(
                Modifier::empty()
                    .fill_max_size()
                    .padding_each(BAR_PAD, 0.0, 0.0, 0.0),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || BarTitles(&shared),
            );
            let shared = Rc::clone(&right);
            Row(
                Modifier::empty()
                    .fill_max_size()
                    .padding_each(0.0, 0.0, BAR_PAD, 0.0),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::End)
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || BarStatus(&shared),
            );
        },
    );
}

#[composable(no_skip)]
fn BarTitles(shared: &Shared) {
    let s = shared.borrow();
    let slots = bar_slots(&s, &Front::of(&s));
    let follow = s.desktop.bar_menu.is_some() || s.desktop.open_menubar_menu.is_some();
    for ShellBarSlotEntry { kind, label, .. } in slots {
        let open = slot_is_open(&s.desktop, kind);
        let shared = Rc::clone(shared);
        let toggle = move || toggle_slot(&shared, kind);
        match kind {
            ShellBarSlotKind::System => BarSymbol(
                "bar:system".into(),
                "System".into(),
                Symbol::Logo,
                None,
                String::new(),
                open,
                follow,
                toggle,
            ),
            kind => {
                let bold = kind == ShellBarSlotKind::App;
                let tag = match shell_bar_slot_static_tag(kind) {
                    Some(static_tag) => String::from(static_tag),
                    None => {
                        let mut tag = String::with_capacity(16);
                        write_shell_bar_slot_tag_into(&mut tag, kind);
                        tag
                    }
                };
                BarText(tag, label.into_owned(), bold, open, follow, toggle);
            }
        }
    }
}

pub(super) fn link_symbol(link: Option<&crate::net::DesktopLink>) -> Symbol {
    match link {
        Some(link) if link.wireless => {
            if link.up {
                Symbol::Wifi
            } else {
                Symbol::WifiOff
            }
        }
        Some(link) if link.up => Symbol::Ethernet,
        _ => Symbol::EthernetOff,
    }
}

fn battery_look(supply: Supply, battery: &Battery) -> (Symbol, Option<Color>) {
    let symbol = match battery.flow {
        Flow::Charging => Symbol::BatteryCharging,
        _ => Symbol::Battery(shell_battery_level_index(battery.percent)),
    };
    (
        symbol,
        (!supply.plugged && battery.percent <= battery::LOW[0]).then(|| palette().red),
    )
}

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
fn BarStatus(shared: &Shared) {
    use crate::gpu_status::GpuStatus;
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

#[composable(no_skip)]
fn TrayIcon(tray: cranpose::menu_host::HostTray, open: Option<u64>, shared: &Shared) {
    let owner = tray.owner;
    let has_menu = !tray.spec.menu.is_empty();
    let icon = tray.spec.icon.clone();
    let shared = Rc::clone(shared);
    let fill = if open == Some(owner) {
        palette().control_pressed
    } else {
        Color::TRANSPARENT
    };
    let mut tray_tag = String::with_capacity(28);
    write_prefixed_u64_into(&mut tray_tag, "bar:tray:", owner);
    Button(
        Modifier::empty()
            .test_tag(tray_tag)
            .content_description(tray.spec.tooltip.clone())
            .height(metric::CONTROL_H)
            .background(fill)
            .rounded_corners(radius::CONTROL)
            .padding_symmetric(space::S, 4.0),
        ButtonSpec::default(),
        move || {
            if !has_menu {
                let _ = cranpose::menu_host::invoke_tray_action(owner);
            }
            let mut s = shared.borrow_mut();
            let next = (has_menu && s.desktop.open_tray_id != Some(owner)).then_some(owner);
            s.desktop.close_popovers();
            s.desktop.open_tray_id = next;
            s.notify();
        },
        move || {
            Image(
                Painter::from_bitmap(icon.clone()),
                None,
                Modifier::empty().size_points(16.0, 16.0),
                Alignment::CENTER,
                ContentScale::Fit,
                1.0,
                None,
            );
        },
    );
}
