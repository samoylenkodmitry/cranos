//! Desktop outside the windows: menu bar, menus, Control Center, clipboard and notifications.
//!
//! The design crate `cranos-shell` draws the parts. This module gives them the state of the
//! kernel. Each part reads `UiShared` while it composes and compares `rev`, so it follows
//! each `UiShared::notify`.

use alloc::borrow::Cow;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::fmt::Write as _;
use core::time::Duration;

use cranos_runtime::battery::{self, Battery, Flow, Supply};
use cranos_runtime::clipboard::ClipboardPolicy;
use cranos_runtime::compose_shell_files_hotpath::{
    mark_duplicate_names_in, write_clipboard_about_into, write_container_detail_into,
    write_end_lines_joined_into, write_end_tag_into, write_ipv4_into, write_perf_facts_into,
    write_prefixed_str_into, write_quoted_field_error_into, write_suffixed_str_into,
    write_window_count_hint_into,
};
use cranos_runtime::focus_contract::{HostWindowId, V2DockTask};
use cranos_runtime::hotkeys::HotkeyAction;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    shell_banner_rows, shell_battery_level_index, shell_wallpaper_band_rows,
    write_numbered_program_name_into, write_shell_ram_programs_warning_into,
    write_shell_unsaved_files_warning_into, write_shortcut_modifiers_into,
};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    ShellDupBitset, ShellMenuPathBuf, shell_control_center_height, shell_power_profile_index,
    shell_wallpaper_step_rows,
};
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    ShellBarSlotBuf, ShellBarSlotEntry, ShellBarSlotKind, shell_bar_slot_static_tag,
    shell_bar_title_cow, shell_calendar_x, shell_menu_popover_top, write_shell_bar_slot_tag_into,
};
use cranos_runtime::session_end::{Area, Goal, View, panel_corner};
use cranos_runtime::ui_frame_hotpath::{
    ModelActivityKind, workspace_number_str, write_guest_name_into, write_keyboard_pill_into,
    write_model_activity_into, write_percent_into, write_prefixed_u64_into,
    write_workspace_label_into,
};
use cranos_shell::calendar;
use cranos_shell::controls::{ButtonKind, IconButton, Label, PushButton, Segments, Slider, panel};
use cranos_shell::edge;
use cranos_shell::icons::{AppIcon, Symbol, SymbolView};
use cranos_shell::menu::{Command, Menu, MenuItem, menu_height, menu_width};
use cranos_shell::shell::{self as parts, BarSymbol, BarText, ControlTile};
use cranos_shell::theme::{metric, palette, radius, size, space, strong, text};
use cranpose::{WindowConfig, WindowFocus, WindowLevel, WindowModifierExt, prelude::*};

use crate::applications::Entry;
use crate::desktop::{AppId, BarMenu, DOCK_AREA_H, DesktopState, LayoutMode, SnapZone, TOP_BAR_H};
use crate::llm_session::SessionPhase;
use crate::svm_uefi::windows_base::State;
use crate::system_ui::SystemTab;
use crate::ui::{UiAction, UiHandle, UiShared};

pub type Shared = Rc<RefCell<UiShared>>;

/// Space between the menu bar and a popover, and between a popover and the screen edge.
pub const GAP: f32 = 6.0;

/// Callback that closes the open menu and queues one action.
pub fn act(shared: &Shared, action: UiAction) -> impl Fn() + 'static {
    let shared = Rc::clone(shared);
    move || {
        let mut s = shared.borrow_mut();
        s.desktop.close_popovers();
        s.actions.push(action.clone());
        s.notify();
    }
}

/// Callback that closes the open menu and changes the desktop state.
pub fn change(shared: &Shared, run: impl Fn(&mut DesktopState) + 'static) -> impl Fn() + 'static {
    let shared = Rc::clone(shared);
    move || {
        let mut s = shared.borrow_mut();
        s.desktop.close_popovers();
        run(&mut s.desktop);
        s.notify();
    }
}

pub fn open_settings(shared: &Shared, tab: SystemTab) -> impl Fn() + 'static {
    let shared = Rc::clone(shared);
    move || {
        let mut s = shared.borrow_mut();
        crate::system_ui::select_tab(&mut s, tab);
        s.actions.push(UiAction::WinOpen(AppId::Triage));
        s.desktop.close_popovers();
        s.notify();
    }
}

/// Window over the desktop with the shape of a panel.
#[composable]
pub fn Popover(name: &'static str, place: Rect, content: impl Fn() + 'static) {
    let level = WindowLevel::AlwaysOnTop;
    let config = WindowConfig::borderless(name, place.width, place.height)
        .with_position(place.x, place.y)
        .with_shadow(true)
        .with_level(level);
    let frame = Modifier::empty()
        .window(config)
        .size_points(place.width, place.height);
    Box(
        panel(frame, edge::corner(true, level, place.height)),
        BoxSpec::default(),
        move || content(),
    );
}

/// Panel that shows a message and never takes the keyboard.
#[composable]
pub fn Banner(name: String, place: Rect, content: impl Fn() + 'static) {
    let level = WindowLevel::Overlay;
    let config = WindowConfig::borderless(name, place.width, place.height)
        .with_position(place.x, place.y)
        .with_shadow(true)
        .with_level(level)
        .with_focus(WindowFocus::Never);
    let frame = Modifier::empty()
        .window(config)
        .size_points(place.width, place.height);
    Box(
        panel(frame, edge::corner(true, level, place.height)),
        BoxSpec::default(),
        move || content(),
    );
}

/// Menu with its left edge at `x`, inside the screen.
#[composable]
pub fn MenuPopover(name: &'static str, x: f32, y: f32, screen: Size, items: Vec<MenuItem>) {
    let width = menu_width(&items);
    let height = menu_height(&items).min(screen.height - TOP_BAR_H - DOCK_AREA_H);
    let place = Rect {
        x: x.min(screen.width - width - GAP).max(GAP),
        y: y.min(screen.height - height - GAP).max(TOP_BAR_H),
        width,
        height,
    };
    Popover(name, place, move || Menu(items.clone()));
}

enum Front<'a> {
    Desktop,
    Builtin(AppId),
    Guest(HostWindowId, String),
    Native(&'a str),
}

impl<'a> Front<'a> {
    fn of(s: &'a UiShared) -> Self {
        let d = &s.desktop;
        let guest = d
            .active_native_window
            .and_then(crate::live_window::v2_host_id_for_state)
            .and_then(|host| Some((host, crate::live_window::v2_app_label(host)?.0)));
        if let Some((host, label)) = guest {
            return Self::Guest(host, label);
        }
        let top_builtin = d
            .active_native_window
            .is_none_or(|state| crate::desktop_apps::builtin_app_of(state).is_some());
        match (top_builtin, d.active_native_title.as_deref(), d.focused()) {
            (false, Some(title), _) if !title.is_empty() => Self::Native(title),
            (_, _, Some(id)) => Self::Builtin(id),
            _ => Self::Desktop,
        }
    }

    fn guest_window(&self) -> Option<HostWindowId> {
        match self {
            Self::Guest(host, _) => Some(*host),
            _ => None,
        }
    }

    fn name_cow(&self) -> Cow<'_, str> {
        match self {
            Self::Desktop => Cow::Borrowed("Desktop"),
            Self::Builtin(AppId::Guest) => Cow::Owned(window_name(AppId::Guest)),
            Self::Builtin(id) => Cow::Borrowed(id.name()),
            Self::Guest(_, name) => Cow::Borrowed(name.as_str()),
            Self::Native(name) => Cow::Borrowed(*name),
        }
    }
}

const BAR_PAD: f32 = 6.0;

fn bar_slots(s: &UiShared, front: &Front<'_>) -> ShellBarSlotBuf {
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

fn bar_menu_for_kind(kind: ShellBarSlotKind) -> Option<BarMenu> {
    match kind {
        ShellBarSlotKind::System => Some(BarMenu::System),
        ShellBarSlotKind::App => Some(BarMenu::App),
        ShellBarSlotKind::Container => Some(BarMenu::Container),
        ShellBarSlotKind::Window => Some(BarMenu::Window),
        ShellBarSlotKind::Host { .. } => None,
    }
}

fn slot_is_open(d: &DesktopState, kind: ShellBarSlotKind) -> bool {
    match kind {
        ShellBarSlotKind::Host { owner, index } => matches!(
            d.open_menubar_menu,
            Some((o, i, focus, _)) if o == owner && i == index as usize && focus == d.focus_gen
        ),
        other => d.bar_menu == bar_menu_for_kind(other),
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
            other => s.desktop.bar_menu = bar_menu_for_kind(other),
        }
    }
    s.notify();
}

fn model_activity(s: &UiShared) -> Option<String> {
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

fn link_symbol(link: Option<&crate::net::DesktopLink>) -> Symbol {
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

/// Every open menu, popover and notification.
#[composable]
pub fn Popovers(rev: u64, handle: UiHandle) {
    let _ = rev;
    let shared = handle.0;
    let s = shared.borrow();
    let d = &s.desktop;
    let screen = Size::new(d.screen_w, d.screen_h);

    if d.bar_menu.is_some() || d.open_menubar_menu.is_some() {
        let front = Front::of(&s);
        let slots = bar_slots(&s, &front);
        for (kind, _, x) in slots.iter() {
            if !slot_is_open(d, kind) {
                continue;
            }
            let (name, items) = match kind {
                ShellBarSlotKind::System => ("__system_menu", system_menu(&shared, d)),
                ShellBarSlotKind::App => ("__app_menu", app_menu(&shared, &front)),
                ShellBarSlotKind::Window => ("__window_menu", window_menu(&shared, d, &front)),
                ShellBarSlotKind::Container => {
                    ("__container_menu", container_menu(&shared, &front))
                }
                ShellBarSlotKind::Host { owner, index } => (
                    "__app_menubar",
                    host_menu(&shared, d, owner, index as usize),
                ),
            };
            if !items.is_empty() {
                MenuPopover(name, x, TOP_BAR_H + 2.0, screen, items);
            }
        }
    }

    if let Some(owner) = d.open_tray_id
        && let Some(tray) = cranpose::menu_host::trays()
            .into_iter()
            .find(|t| t.owner == owner)
    {
        let mut items = Vec::with_capacity(tray.spec.menu.len() + 1);
        if !tray.spec.tooltip.is_empty() {
            items.push(MenuItem::Title(tray.spec.tooltip.clone()));
        }
        let mut path = ShellMenuPathBuf::new();
        host_entries(
            &shared,
            &tray.spec.menu,
            &mut path,
            HostMenu::Tray(owner),
            &mut items,
        );
        MenuPopover("__tray_menu", screen.width, TOP_BAR_H + 2.0, screen, items);
    }
    if let Some((x, y)) = d.context_menu {
        MenuPopover(
            "__context_menu",
            x,
            TOP_BAR_H + y,
            screen,
            desktop_menu(&shared, d),
        );
    } else if let Some(menu) = &d.choices {
        MenuPopover(
            "__choices",
            menu.x - 16.0,
            menu.y + 8.0,
            screen,
            menu.items.clone(),
        );
    }
    if let Some((name, x, items)) = crate::dock_ui::open_menu(&shared, &s) {
        let top = shell_menu_popover_top(screen.height, DOCK_AREA_H, menu_height(&items));
        MenuPopover(name, x, top, screen, items);
    }
    if d.power_menu_open {
        ControlCenter(&shared, &s);
    }
    if let (Some(page), Some(now)) = (d.calendar, crate::local_time::now()) {
        let shared = Rc::clone(&shared);
        let place = Rect {
            x: shell_calendar_x(screen.width, calendar::WIDTH, GAP),
            y: TOP_BAR_H + GAP,
            width: calendar::WIDTH,
            height: calendar::HEIGHT,
        };
        Popover("__calendar", place, move || {
            let turn = Rc::clone(&shared);
            let turn = move |to| change(&turn, move |d| d.calendar = Some(to))();
            calendar::Calendar(
                now,
                crate::local_time::zone_text(),
                page,
                turn,
                open_settings(&shared, SystemTab::General),
            );
        });
    }
    if d.notices.open {
        crate::notices::Panel(&shared, d);
    }
    if d.clipboard_open {
        ClipboardPanel(&shared, screen, d.clipboard_target);
    }
    if let Some(goal) = d.end_dialog {
        EndDialog(&shared, screen, goal);
    }
    if let Some(question) = &d.link_question {
        crate::links::QuestionPanel(&shared, question, screen);
    }
    if let Some(shown) = &d.memory_question {
        crate::old_memory::QuestionPanel(&shared, shown, screen);
    }
    Notifications(&shared, &s);
    if let Some(zone) = d.snap_preview {
        SnapPreview(zone, d);
    }
}

fn system_menu(shared: &Shared, d: &DesktopState) -> Vec<MenuItem> {
    let launcher = change(shared, DesktopState::open_launcher);
    vec![
        Command::new(
            "About This Computer",
            open_settings(shared, SystemTab::General),
        )
        .tag("menu:about")
        .into(),
        MenuItem::Separator,
        Command::new(
            "System Settings…",
            open_settings(shared, SystemTab::default()),
        )
        .tag("menu:settings")
        .into(),
        Command::new("App Installer…", act(shared, UiAction::OpenAppInstaller))
            .tag("menu:installer")
            .into(),
        MenuItem::Separator,
        Command::new("Applications…", launcher)
            .tag("menu:launcher")
            .hint(shortcut(&HotkeyAction::OpenLauncher))
            .into(),
        Command::new("Show Desktop", act(shared, UiAction::WinMinimizeAll))
            .tag("menu:show-desktop")
            .into(),
        workspace_command(shared, d, 0).into(),
        workspace_command(shared, d, 1).into(),
        MenuItem::Separator,
        Command::new("Sleep", act(shared, UiAction::Sleep))
            .tag("menu:sleep")
            .into(),
        Command::new("Restart…", act(shared, UiAction::AskEnd(RESTART)))
            .tag("menu:restart")
            .into(),
        Command::new("Shut Down…", act(shared, UiAction::AskEnd(Goal::PowerOff)))
            .tag("menu:shutdown")
            .into(),
        MenuItem::Separator,
        Command::new("Lock Screen", act(shared, UiAction::LockScreen))
            .tag("menu:lock")
            .hint(shortcut(&HotkeyAction::LockScreen))
            .into(),
    ]
}

fn workspace_command(shared: &Shared, d: &DesktopState, ws: u8) -> Command {
    let mut hint = String::with_capacity(16);
    write_window_count_hint_into(d.ws_open_count(ws), &mut hint);
    let mut label = String::with_capacity(12);
    write_prefixed_u64_into(&mut label, "Desktop ", u64::from(ws) + 1);
    let mut tag = String::with_capacity(16);
    write_prefixed_u64_into(&mut tag, "menu:desktop:", u64::from(ws) + 1);
    Command::new(label, act(shared, UiAction::SwitchWorkspace(ws)))
        .tag(tag)
        .hint(hint)
        .checked(d.active_ws == ws)
}

/// Keys of an action, as the user set them.
pub fn shortcut(action: &HotkeyAction) -> String {
    crate::system_config::effective_hotkeys()
        .into_iter()
        .find(|h| h.action == *action)
        .map(|h| h.chord.display_label())
        .unwrap_or_default()
}

/// Name of the program in the window of a built-in app.
pub fn window_name(id: AppId) -> String {
    let guest = (id == AppId::Guest)
        .then(crate::live_window::common_window_name)
        .flatten();
    guest.unwrap_or_else(|| String::from(id.name()))
}

/// Action that ends the program in the window of a built-in app. The page with all containers ends
/// no guest.
pub fn quit(id: AppId) -> UiAction {
    if id == AppId::Guest && crate::live_window::common_window_name().is_some() {
        return quit_guest(crate::live_window::common_surface());
    }
    UiAction::WinClose(id)
}

/// Text beside a command that closes a program, and beside one that ends it. Both are empty for a
/// program without kept memory, because both commands end it.
pub const fn close_hint(keeps: bool) -> &'static str {
    if keeps { "Continues later" } else { "" }
}

pub const fn quit_hint(keeps: bool) -> &'static str {
    if keeps { "Starts new" } else { "" }
}

/// Action of each "Quit" for a guest that uses the common window.
pub fn quit_guest(surface: u64) -> UiAction {
    UiAction::QuitGuest(surface)
}

fn app_menu(shared: &Shared, front: &Front<'_>) -> Vec<MenuItem> {
    match front {
        Front::Builtin(id) => {
            let name = front.name_cow();
            let keeps = *id == AppId::Guest
                && crate::home_mark::can_keep(crate::live_window::common_surface());
            let mut hide_lbl = String::with_capacity(5 + name.len());
            write_prefixed_str_into("Hide ", &name, &mut hide_lbl);
            let mut quit_lbl = String::with_capacity(5 + name.len());
            write_prefixed_str_into("Quit ", &name, &mut quit_lbl);
            vec![
                MenuItem::Title(String::from(id.summary())),
                MenuItem::Separator,
                Command::new(hide_lbl, act(shared, UiAction::WinMinimize(*id)))
                    .tag("menu:hide")
                    .into(),
                Command::new(quit_lbl, act(shared, quit(*id)))
                    .tag("menu:quit")
                    .hint(quit_hint(keeps))
                    .into(),
            ]
        }
        Front::Guest(window, name) => {
            let mut quit_lbl = String::with_capacity(5 + name.len());
            write_prefixed_str_into("Quit ", name, &mut quit_lbl);
            vec![
                Command::new(
                    "Close Window",
                    act(shared, UiAction::CloseV2Window(*window)),
                )
                .tag("menu:close")
                .hint(close_hint(
                    crate::live_window::closes_program(*window).is_some(),
                ))
                .into(),
                Command::new(quit_lbl, act(shared, UiAction::QuitProgram(*window)))
                    .tag("menu:quit")
                    .hint(quit_hint(crate::live_window::can_keep_program(*window)))
                    .into(),
            ]
        }
        _ => vec![
            Command::new("Open Files", act(shared, UiAction::WinOpen(AppId::Files))).into(),
            Command::new(
                "Open Terminal",
                act(shared, UiAction::WinOpen(AppId::Terminal)),
            )
            .into(),
            MenuItem::Separator,
            Command::new("Show Desktop", act(shared, UiAction::WinMinimizeAll)).into(),
        ],
    }
}

fn window_menu(shared: &Shared, d: &DesktopState, front: &Front<'_>) -> Vec<MenuItem> {
    let mut items = Vec::with_capacity(16);
    if let Front::Builtin(id) = *front {
        let snap = |label: &'static str, tag: &'static str, zone: SnapZone| {
            Command::new(label, change(shared, move |d| d.snap_window(id, zone))).tag(tag)
        };
        let other = 1 - d.active_ws;
        let mut move_label = String::with_capacity(20);
        write_prefixed_u64_into(&mut move_label, "Move to Desktop ", u64::from(other) + 1);
        items.extend([
            Command::new("Minimize", act(shared, UiAction::WinMinimize(id)))
                .tag("menu:minimize")
                .into(),
            Command::new("Zoom", act(shared, UiAction::WinMaximize(id)))
                .tag("menu:zoom")
                .into(),
            MenuItem::Separator,
            snap("Left Half", "menu:left-half", SnapZone::Left).into(),
            snap("Right Half", "menu:right-half", SnapZone::Right).into(),
            Command::new(
                move_label,
                change(shared, move |d| d.move_to_workspace(id, other)),
            )
            .tag("menu:move")
            .into(),
            MenuItem::Separator,
        ]);
    }
    if let Front::Guest(host, _) = *front {
        items.extend([
            Command::new("Minimize", act(shared, UiAction::MinimizeV2Window(host)))
                .tag("menu:minimize")
                .into(),
            Command::new("Zoom", act(shared, UiAction::ZoomV2Window(host)))
                .tag("menu:zoom")
                .enabled(crate::live_window::can_zoom(host))
                .into(),
            MenuItem::Separator,
        ]);
    }
    items.push(tile_command(shared, d));
    let mut has_window_sep = false;
    let mut push_window = |item: MenuItem| {
        if !has_window_sep {
            items.push(MenuItem::Separator);
            has_window_sep = true;
        }
        items.push(item);
    };
    let is_front = |id| matches!(front, Front::Builtin(f) if *f == id);
    for id in crate::dock_ui::open_apps(d) {
        let command = Command::new(id.name(), act(shared, UiAction::open(id)));
        push_window(command.checked(is_front(id)).into());
    }
    for guest in crate::live_window::common_guests() {
        let show = UiAction::ShowGuest {
            binding: guest.binding,
            launch: guest.launch,
            dock: false,
        };
        let command = Command::new(guest.label, act(shared, show));
        push_window(
            command
                .checked(guest.shown && is_front(AppId::Guest))
                .into(),
        );
    }
    for task in crate::live_window::v2_dock_tasks(48) {
        let command = Command::new(
            guest_name(&task),
            act(shared, UiAction::FocusV2Window(task.host_id)),
        )
        .checked(task.focused);
        push_window(command.into());
    }
    for (entry, name) in running_programs() {
        let run = act(shared, UiAction::OpenApplication(entry.status.handle));
        let checked = matches!(front, Front::Native(f) if *f == entry.name);
        push_window(Command::new(name, run).checked(checked).into());
    }
    items
}

fn tile_command(shared: &Shared, d: &DesktopState) -> MenuItem {
    Command::new("Tile Windows", act(shared, UiAction::ToggleLayout))
        .tag("menu:tile")
        .checked(d.layout == LayoutMode::Tiled)
        .into()
}

fn container_menu(shared: &Shared, front: &Front<'_>) -> Vec<MenuItem> {
    let Some(info) = crate::live_window::container_info(front.guest_window()) else {
        return Vec::new();
    };
    let surface = info.binding.surface;
    let mut detail = String::with_capacity(32 + info.label.len());
    write_container_detail_into(
        &info.label,
        info.saved,
        info.active_windows as usize,
        &mut detail,
    );
    let mut items = Vec::with_capacity(12);
    items.push(MenuItem::Title(detail));
    if !info.image.is_empty() {
        let mut image_title = String::with_capacity(12 + info.image.len());
        write_quoted_field_error_into("Image ", &info.image, ".img", &mut image_title);
        items.push(MenuItem::Title(image_title));
    }
    let sessions = crate::live_window::active_sessions_info();
    if sessions.len() >= 2 {
        items.push(MenuItem::Separator);
        for (other, label) in sessions {
            let chosen = other == surface;
            let run: Rc<dyn Fn()> = if chosen {
                Rc::new(change(shared, |_| {}))
            } else {
                Rc::new(act(shared, UiAction::SelectGuest(surface, other)))
            };
            let mut tag = String::with_capacity(32);
            write_prefixed_u64_into(&mut tag, "menu:container:", other);
            items.push(
                Command::new(label, move || run())
                    .tag(tag)
                    .checked(chosen)
                    .into(),
            );
        }
    }
    items.push(MenuItem::Separator);
    if let Some(app) = info.app_index {
        let edit = act(shared, UiAction::OpenContainerEditor(Some(app)));
        items.push(
            Command::new("Folders and Settings…", edit)
                .tag("menu:container-settings")
                .into(),
        );
        let relaunch = if info.saved {
            UiAction::RelaunchGuest(surface, app)
        } else {
            UiAction::StartGuest(Some(app), true)
        };
        let relaunch = act(shared, relaunch);
        items.push(
            Command::new("Relaunch App", relaunch)
                .tag("menu:relaunch")
                .into(),
        );
    }
    // The settings of the container open this view.
    if crate::win_agent_host::recovery_desktop_active() {
        let back = act(shared, UiAction::SetWinRecoveryDesktop(false));
        items.push(
            Command::new("Return to App Windows", back)
                .tag("menu:recovery")
                .into(),
        );
    }
    let all = act(shared, UiAction::ShowContainers { dock: false });
    items.push(
        Command::new("All Containers…", all)
            .tag("menu:containers")
            .into(),
    );
    items.push(MenuItem::Separator);
    let close = act(shared, UiAction::CloseGuest(surface));
    let hint = close_hint(crate::home_mark::can_keep(surface));
    items.push(
        Command::new("Close Container", close)
            .tag("menu:close-container")
            .hint(hint)
            .into(),
    );
    items
}

fn desktop_menu(shared: &Shared, d: &DesktopState) -> Vec<MenuItem> {
    let other = 1 - d.active_ws;
    let mut switch_label = String::with_capacity(24);
    write_prefixed_u64_into(
        &mut switch_label,
        "Switch to Desktop ",
        u64::from(other) + 1,
    );
    vec![
        Command::new("Applications…", change(shared, DesktopState::open_launcher)).into(),
        Command::new(
            AppId::Models.name(),
            act(shared, UiAction::WinOpen(AppId::Models)),
        )
        .into(),
        Command::new(
            "System Settings…",
            act(shared, UiAction::WinOpen(AppId::Triage)),
        )
        .into(),
        MenuItem::Separator,
        tile_command(shared, d),
        Command::new("Show Desktop", act(shared, UiAction::WinMinimizeAll)).into(),
        Command::new(switch_label, act(shared, UiAction::SwitchWorkspace(other))).into(),
        MenuItem::Separator,
        Command::new("Sleep", act(shared, UiAction::Sleep)).into(),
        Command::new("Restart…", act(shared, UiAction::AskEnd(RESTART))).into(),
        Command::new("Shut Down…", act(shared, UiAction::AskEnd(Goal::PowerOff))).into(),
    ]
}

#[derive(Clone, Copy)]
enum HostMenu {
    Tray(u64),
    Bar {
        owner: u64,
        index: usize,
        focus: u64,
        revision: u64,
    },
}

impl HostMenu {
    fn invoke(self, shared: &Shared, path: &[usize]) {
        match self {
            Self::Tray(owner) => {
                let _ = cranpose::menu_host::invoke_tray_entry(owner, path);
            }
            Self::Bar {
                owner,
                index,
                focus,
                revision,
            } => {
                let current = shared.borrow().desktop.focus_gen == focus
                    && cranpose::menu_host::revision() == revision;
                if current {
                    let _ = cranpose::menu_host::invoke_menu_bar_entry(owner, index, path);
                }
            }
        }
    }
}

fn host_menu(shared: &Shared, d: &DesktopState, owner: u64, index: usize) -> Vec<MenuItem> {
    let revision = cranpose::menu_host::revision();
    let current = d
        .open_menubar_menu
        .is_some_and(|(.., menu_revision)| menu_revision == revision);
    let menu = cranpose::menu_host::menu_bars()
        .into_iter()
        .find(|b| b.owner == owner)
        .and_then(|b| b.menus.into_iter().nth(index));
    let (true, Some(menu)) = (current, menu) else {
        return Vec::new();
    };
    let target = HostMenu::Bar {
        owner,
        index,
        focus: d.focus_gen,
        revision,
    };
    let mut items = Vec::with_capacity(menu.entries.len());
    let mut path = ShellMenuPathBuf::new();
    host_entries(shared, &menu.entries, &mut path, target, &mut items);
    items
}

fn host_entries(
    shared: &Shared,
    entries: &[cranpose::menu_host::MenuEntry],
    path: &mut ShellMenuPathBuf,
    target: HostMenu,
    items: &mut Vec<MenuItem>,
) {
    use cranpose::menu_host::MenuEntry;
    let make_run = |shared: &Shared, path: &ShellMenuPathBuf| {
        let (shared, owned_path) = (Rc::clone(shared), path.to_vec_snapshot());
        move || {
            target.invoke(&shared, &owned_path);
            let mut s = shared.borrow_mut();
            s.desktop.close_popovers();
            s.notify();
        }
    };
    for (index, entry) in entries.iter().enumerate() {
        path.push(index);
        match entry {
            MenuEntry::Separator => items.push(MenuItem::Separator),
            MenuEntry::Item(item) => {
                let run = make_run(shared, path);
                let hint = item.shortcut.map(shortcut_hint).unwrap_or_default();
                let command = Command::new(item.label.clone(), run)
                    .hint(hint)
                    .enabled(item.enabled);
                items.push(command.into());
            }
            MenuEntry::Check(item) => {
                let run = make_run(shared, path);
                let command = Command::new(item.label.clone(), run)
                    .checked(item.checked)
                    .enabled(item.enabled);
                items.push(command.into());
            }
            MenuEntry::Submenu(sub) => {
                items.push(MenuItem::Title(sub.title.clone()));
                host_entries(shared, &sub.entries, path, target, items);
            }
        }
        path.pop();
    }
}

fn shortcut_hint(shortcut: cranpose::menu_host::KeyShortcut) -> String {
    let m = shortcut.modifiers;
    let mut out = String::with_capacity(24);
    write_shortcut_modifiers_into(&mut out, m.ctrl, m.alt, m.shift, m.meta);
    let _ = write!(out, "{:?}", shortcut.key);
    out
}

struct ControlCenterText {
    network: String,
    model: String,
    heat: String,
    facts: String,
}

const CONTROL_CENTER_W: f32 = 356.0;
const CONTROL_CENTER_H: f32 = 382.0;
const BATTERY_GROUP_H: f32 = 66.0;
const BRIGHTNESS_GROUP_H: f32 = 66.0;

#[composable(no_skip)]
fn ControlCenter(shared: &Shared, s: &UiShared) {
    use crate::gpu_status::GpuStatus;
    let d = &s.desktop;
    let supply = crate::battery::supply();
    let brightness = crate::brightness::percent();
    let place = Rect {
        x: d.screen_w - CONTROL_CENTER_W - GAP,
        y: TOP_BAR_H + GAP,
        width: CONTROL_CENTER_W,
        height: shell_control_center_height(
            CONTROL_CENTER_H,
            supply.is_some(),
            BATTERY_GROUP_H,
            brightness.is_some(),
            BRIGHTNESS_GROUP_H,
            d.screen_h,
            TOP_BAR_H,
            GAP,
        ),
    };
    let link = s.sys.link.as_ref().filter(|_| !s.airgap_mode);
    let network = match link {
        _ if s.airgap_mode => String::from("Air gap, off"),
        None => s.sys.net_summary.clone(),
        Some(link) => match link.address {
            Some(octets) => {
                let mut ip = String::with_capacity(16);
                write_ipv4_into(octets, &mut ip);
                ip
            }
            None if link.up => String::from("No address"),
            None => String::from("Not connected"),
        },
    };
    let network_name = match link {
        Some(link) if link.wireless => "Wi-Fi",
        Some(_) => "Ethernet",
        None => "Network",
    };
    let online = link.is_some_and(|link| link.up);
    let network_symbol = link_symbol(link);
    let model = model_activity(s).unwrap_or_else(|| {
        if s.sys.has_model {
            s.sys.model_name.clone()
        } else {
            String::from("Not loaded")
        }
    });
    let has_model = s.sys.has_model;
    let gpu = d.gpu;
    let gpu_on = matches!(gpu, GpuStatus::Native | GpuStatus::Venus(_));
    let tiled = d.layout == LayoutMode::Tiled;
    let ws = d.active_ws;
    let audio = crate::audio::config();
    let profile = shell_power_profile_index(&s.power_label);
    let mut facts = String::with_capacity(48);
    write_perf_facts_into(
        s.perf.last_tok_per_sec_x10,
        s.perf.last_gb_per_sec_x10,
        s.perf.kv_pos,
        &mut facts,
    );
    let cc_text = Rc::new(ControlCenterText {
        network,
        model,
        heat: s.thermal_pill.clone(),
        facts,
    });
    let shared = Rc::clone(shared);
    Popover("__quick_settings", place, move || {
        let p = palette();
        let cc_text = Rc::clone(&cc_text);
        let shared = Rc::clone(&shared);
        Column(
            Modifier::empty().fill_max_size().padding(space::M),
            ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
            move || {
                let (net_click, ai_click) = (
                    Rc::new(open_settings(&shared, SystemTab::Network)),
                    Rc::new(act(&shared, UiAction::WinOpen(AppId::Models))),
                );
                let net_text = Rc::clone(&cc_text);
                let model_text = Rc::clone(&cc_text);
                TilePair(
                    move || {
                        let run = Rc::clone(&net_click);
                        ControlTile(
                            "control:network".into(),
                            network_symbol,
                            online,
                            network_name.into(),
                            net_text.network.clone(),
                            move || run(),
                        );
                    },
                    move || {
                        let run = Rc::clone(&ai_click);
                        ControlTile(
                            "control:model".into(),
                            Symbol::Pulse,
                            has_model,
                            "AI Model".into(),
                            model_text.model.clone(),
                            move || run(),
                        );
                    },
                );
                let (gpu_click, tile_click) = (
                    Rc::new(act(&shared, UiAction::WinOpen(AppId::Models))),
                    Rc::new(act(&shared, UiAction::ToggleLayout)),
                );
                TilePair(
                    move || {
                        let run = Rc::clone(&gpu_click);
                        ControlTile(
                            "control:gpu".into(),
                            Symbol::Chip,
                            gpu_on,
                            "Graphics".into(),
                            gpu.label(),
                            move || run(),
                        );
                    },
                    move || {
                        let run = Rc::clone(&tile_click);
                        ControlTile(
                            "control:tile".into(),
                            Symbol::Tiles,
                            tiled,
                            "Tile Windows".into(),
                            if tiled { "On".into() } else { "Off".into() },
                            move || run(),
                        );
                    },
                );
                if let Some(supply) = supply {
                    let mut percent = String::with_capacity(8);
                    if let Some(battery) = supply.battery {
                        write_percent_into(&mut percent, u64::from(battery.percent));
                    }
                    ControlGroup("Battery".into(), percent, move || {
                        let style = text(palette().label_secondary, size::SMALL);
                        Label(
                            battery::describe(supply),
                            style,
                            Modifier::empty().test_tag("control:battery"),
                        );
                    });
                }
                if let Some(percent) = brightness {
                    let bright = Rc::clone(&shared);
                    let mut pct = String::with_capacity(8);
                    write_percent_into(&mut pct, u64::from(percent));
                    ControlGroup("Brightness".into(), pct, move || {
                        let bright = Rc::clone(&bright);
                        let value = f32::from(percent) / 100.0;
                        Slider(
                            "control:brightness".into(),
                            "Brightness".into(),
                            value,
                            true,
                            move |value| {
                                crate::brightness::set(libm::roundf(value * 100.0) as u8);
                                bright.borrow_mut().notify();
                            },
                        );
                    });
                }
                let sound = Rc::clone(&shared);
                let mut vol_pct = String::with_capacity(8);
                write_percent_into(&mut vol_pct, u64::from(audio.volume_pct));
                ControlGroup("Sound".into(), vol_pct, move || {
                    SoundRow(&sound, audio);
                });
                let power = Rc::clone(&shared);
                ControlGroup("Performance".into(), cc_text.heat.clone(), move || {
                    let power = Rc::clone(&power);
                    let labels = vec!["Auto".into(), "Quiet".into(), "Turbo".into()];
                    Segments("control:power".into(), labels, profile, move |index| {
                        let name = ["Auto", "Quiet", "Turbo"][index.min(2)];
                        power
                            .borrow_mut()
                            .actions
                            .push(UiAction::SetPowerProfile(name));
                    });
                });
                let spaces = Rc::clone(&shared);
                ControlGroup("Desktop".into(), String::new(), move || {
                    let spaces = Rc::clone(&spaces);
                    let labels = vec!["Desktop 1".into(), "Desktop 2".into()];
                    Segments(
                        "control:desktop".into(),
                        labels,
                        usize::from(ws),
                        move |index| {
                            act(&spaces, UiAction::SwitchWorkspace(index as u8))();
                        },
                    );
                });
                let facts_text = Rc::clone(&cc_text);
                let sleep = Rc::new(act(&shared, UiAction::Sleep));
                let restart = Rc::new(act(&shared, UiAction::AskEnd(RESTART)));
                let shut_down = Rc::new(act(&shared, UiAction::AskEnd(Goal::PowerOff)));
                Row(
                    Modifier::empty().fill_max_width(),
                    RowSpec::default()
                        .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                        .vertical_alignment(VerticalAlignment::CenterVertically),
                    move || {
                        Label(
                            facts_text.facts.clone(),
                            text(p.label_secondary, size::SMALL),
                            Modifier::empty().weight(1.0),
                        );
                        let run = Rc::clone(&sleep);
                        PushButton(
                            "control:sleep".into(),
                            "Sleep".into(),
                            ButtonKind::Normal,
                            true,
                            move || run(),
                        );
                        let run = Rc::clone(&restart);
                        PushButton(
                            "control:restart".into(),
                            "Restart…".into(),
                            ButtonKind::Normal,
                            true,
                            move || run(),
                        );
                        let run = Rc::clone(&shut_down);
                        PushButton(
                            "control:shutdown".into(),
                            "Shut Down…".into(),
                            ButtonKind::Normal,
                            true,
                            move || run(),
                        );
                    },
                );
            },
        );
    });
}

#[composable]
fn TilePair(left: impl Fn() + 'static, right: impl Fn() + 'static) {
    let (left, right) = (Rc::new(left), Rc::new(right));
    Row(
        Modifier::empty().fill_max_width(),
        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            let l = Rc::clone(&left);
            Box(
                Modifier::empty().weight(1.0),
                BoxSpec::default(),
                move || l(),
            );
            let r = Rc::clone(&right);
            Box(
                Modifier::empty().weight(1.0),
                BoxSpec::default(),
                move || r(),
            );
        },
    );
}

#[composable]
fn ControlGroup(title: String, value: String, content: impl Fn() + 'static) {
    let p = palette();
    let header = Rc::new((title, value));
    let content = Rc::new(content);
    Column(
        Modifier::empty()
            .fill_max_width()
            .background(p.group)
            .rounded_corners(radius::GROUP)
            .border(1.0, p.separator, RoundedCornerShape::uniform(radius::GROUP))
            .padding_symmetric(10.0, space::S),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(6.0)),
        move || {
            let header = Rc::clone(&header);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Label(
                        header.0.clone(),
                        strong(p.label, size::BODY),
                        Modifier::empty().weight(1.0),
                    );
                    if !header.1.is_empty() {
                        Text(
                            header.1.clone(),
                            Modifier::empty(),
                            text(p.label_secondary, size::SMALL),
                        );
                    }
                },
            );
            content();
        },
    );
}

#[composable(no_skip)]
fn SoundRow(shared: &Shared, audio: cranos_runtime::audio::AudioConfig) {
    fn apply(shared: &Shared, edit: impl Fn(&mut cranos_runtime::audio::AudioConfig)) {
        let mut next = crate::audio::config();
        edit(&mut next);
        let result = crate::audio::apply_config(next);
        let mut s = shared.borrow_mut();
        if let Err(err) = result {
            s.desktop.show_toast(err, crate::cpu::now_nanos());
        }
        s.notify();
    }
    let (mute, set) = (Rc::clone(shared), Rc::clone(shared));
    Row(
        Modifier::empty().fill_max_width(),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let symbol = if audio.muted {
                Symbol::SpeakerOff
            } else {
                Symbol::Speaker
            };
            let mute = Rc::clone(&mute);
            IconButton(
                "control:mute".into(),
                "Mute".into(),
                symbol,
                audio.muted,
                true,
                move || {
                    apply(&mute, |cfg| cfg.muted = !cfg.muted);
                },
            );
            let set = Rc::clone(&set);
            Box(
                Modifier::empty().weight(1.0),
                BoxSpec::default(),
                move || {
                    let set = Rc::clone(&set);
                    let value = f32::from(audio.volume_pct) / 100.0;
                    Slider(
                        "control:volume".into(),
                        "Volume".into(),
                        value,
                        true,
                        move |value| {
                            apply(&set, |cfg| {
                                cfg.volume_pct = libm::roundf(value * 100.0) as u8;
                                cfg.muted = false;
                            });
                        },
                    );
                },
            );
        },
    );
}

const CLIPBOARD_W: f32 = 400.0;
const CLIPBOARD_ROWS: usize = 8;
const CLIPBOARD_ROW_H: f32 = 46.0;

const RESTART: Goal = Goal::Restart { entry: None };

fn end_symbol(goal: Goal) -> Symbol {
    match goal {
        Goal::Restart { .. } => Symbol::Restart,
        Goal::PowerOff => Symbol::Power,
        Goal::Quit => Symbol::Info,
    }
}

#[composable(no_skip)]
fn EndDialog(shared: &Shared, screen: Size, goal: Goal) {
    let mut about = String::with_capacity(160);
    about.push_str("Open programs can save their work first.");
    let (width, mut height) = (300.0, 172.0);
    let mut push_lost = |line: &str| {
        height += 16.0
            * (1.0
                + libm::floorf(parts::text_width(line, size::CAPTION) / (width - 3.0 * space::L)));
        about.push('\n');
        about.push_str(line);
    };
    let programs = crate::vm_snapshot_host::only_in_ram();
    if !programs.is_empty() {
        let mut line = String::with_capacity(64 + programs.len() * 16);
        write_shell_ram_programs_warning_into(&mut line, &programs);
        push_lost(&line);
    }
    let files = shared.borrow().editor.files_in_memory();
    if let Some((first, _)) = files.split_first() {
        let mut line = String::with_capacity(96 + first.len());
        if write_shell_unsaved_files_warning_into(&mut line, AppId::Editor.name(), &files) {
            push_lost(&line);
        }
    }
    let place = Rect {
        x: libm::roundf((screen.width - width) * 0.5),
        y: libm::roundf((screen.height - height) * 0.38),
        width,
        height,
    };
    let shared = Rc::clone(shared);
    let about = Rc::new(about);
    Popover("__restart", place, move || {
        let (shared, about) = (Rc::clone(&shared), Rc::clone(&about));
        Column(
            Modifier::empty().fill_max_size().padding(space::L),
            ColumnSpec::default()
                .vertical_arrangement(LinearArrangement::spaced_by(space::S))
                .horizontal_alignment(HorizontalAlignment::CenterHorizontally),
            move || {
                let p = palette();
                SymbolView(end_symbol(goal), 36.0, p.label);
                let mut question = String::with_capacity(goal.verb().len() + 16);
                write_suffixed_str_into(goal.verb(), " the computer?", &mut question);
                Label(question, strong(p.label, size::BODY), Modifier::empty());
                Text(
                    (*about).clone(),
                    Modifier::empty(),
                    text(p.label_secondary, size::CAPTION),
                );
                let shared = Rc::clone(&shared);
                Row(
                    Modifier::empty().padding_each(0.0, space::S, 0.0, 0.0),
                    RowSpec::default()
                        .horizontal_arrangement(LinearArrangement::spaced_by(space::M)),
                    move || {
                        let cancel = change(&shared, |_| {});
                        PushButton(
                            "restart:cancel".into(),
                            "Cancel".into(),
                            ButtonKind::Normal,
                            true,
                            cancel,
                        );
                        PushButton(
                            "restart:confirm".into(),
                            goal.verb().into(),
                            ButtonKind::Destructive,
                            true,
                            act(&shared, UiAction::EndSession(goal)),
                        );
                    },
                );
            },
        );
    });
}

#[composable(no_skip)]
fn ClipboardPanel(shared: &Shared, screen: Size, target: Option<cranos_runtime::surface::Binding>) {
    let clip = Rc::new(crate::clipboard::ui_snapshot(target));
    let rows = clip.entries.len().min(CLIPBOARD_ROWS);
    let list = if rows == 0 {
        56.0
    } else {
        rows as f32 * (CLIPBOARD_ROW_H + 2.0)
    };
    let container = if clip.focused_binding.is_some() {
        48.0
    } else {
        0.0
    };
    let height = 2.0 * space::M + 32.0 + container + list;
    let place = Rect {
        x: screen.width - CLIPBOARD_W - GAP,
        y: TOP_BAR_H + GAP,
        width: CLIPBOARD_W,
        height: height.min(screen.height - TOP_BAR_H - 2.0 * GAP),
    };
    let shared = Rc::clone(shared);
    Popover("__clipboard_manager", place, move || {
        let (clip, shared) = (Rc::clone(&clip), Rc::clone(&shared));
        Column(
            Modifier::empty().fill_max_size().padding(space::M),
            ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
            move || {
                ClipboardHeader(&shared, clip.entry_count);
                if let Some(binding) = clip.focused_binding {
                    ClipboardContainer(&shared, &clip, binding);
                }
                if clip.entries.is_empty() {
                    Text(
                        "Copy text or a picture in any app. It shows up here. An app in a container gets it after your approval.",
                        Modifier::empty().padding_symmetric(0.0, space::XS),
                        text(palette().label_secondary, size::CAPTION),
                    );
                }
                for index in 0..clip.entries.len().min(CLIPBOARD_ROWS) {
                    ClipboardRow(&shared, &clip, index, index == 0, clip.focused_binding);
                }
            },
        );
    });
}

#[composable(no_skip)]
fn ClipboardHeader(shared: &Shared, count: usize) {
    let shared = Rc::clone(shared);
    Row(
        Modifier::empty().fill_max_width().height(32.0),
        RowSpec::default().vertical_alignment(VerticalAlignment::Top),
        move || {
            let p = palette();
            Label(
                "Clipboard".into(),
                strong(p.label, size::HEADING),
                Modifier::empty().weight(1.0),
            );
            if count > 0 {
                let shared = Rc::clone(&shared);
                PushButton(
                    "clipboard:clear".into(),
                    "Clear".into(),
                    ButtonKind::Normal,
                    true,
                    move || {
                        shared.borrow_mut().actions.push(UiAction::ClearClipboard);
                    },
                );
            }
        },
    );
}

#[composable(no_skip)]
fn ClipboardContainer(
    shared: &Shared,
    clip: &Rc<crate::clipboard::ClipboardUiSnapshot>,
    binding: cranos_runtime::surface::Binding,
) {
    let shared = Rc::clone(shared);
    let clip_label = Rc::clone(clip);
    let auto = clip.focused_policy == ClipboardPolicy::Auto;
    let (needs, shown) = (clip.focused_needs_approval, clip.current_gen);
    Row(
        Modifier::empty().fill_max_width().height(48.0),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let p = palette();
            Column(Modifier::empty().weight(1.0), ColumnSpec::default(), {
                let clip_label = Rc::clone(&clip_label);
                move || {
                    Label(
                        "Send to".into(),
                        text(p.label_secondary, size::SMALL),
                        Modifier::empty(),
                    );
                    Label(
                        clip_label.focused_label.clone(),
                        strong(p.label, size::BODY),
                        Modifier::empty(),
                    );
                }
            });
            let policy = Rc::clone(&shared);
            let labels = vec!["Ask".into(), "Always".into()];
            Segments(
                "clipboard:policy".into(),
                labels,
                usize::from(auto),
                move |index| {
                    if (index == 1) != auto {
                        let action = UiAction::ToggleContainerClipboardPolicy(binding);
                        policy.borrow_mut().actions.push(action);
                    }
                },
            );
            let send = Rc::clone(&shared);
            let kind = if needs {
                ButtonKind::Primary
            } else {
                ButtonKind::Normal
            };
            let label = if needs {
                "Approve and Send"
            } else {
                "Send Now"
            };
            PushButton(
                "clipboard:send".into(),
                label.into(),
                kind,
                true,
                move || {
                    send.borrow_mut()
                        .actions
                        .push(UiAction::ApproveClipboard(binding, shown));
                },
            );
        },
    );
}

#[composable(no_skip)]
fn ClipboardRow(
    shared: &Shared,
    clip: &Rc<crate::clipboard::ClipboardUiSnapshot>,
    index: usize,
    current: bool,
    container: Option<cranos_runtime::surface::Binding>,
) {
    let shared = Rc::clone(shared);
    let entry = &clip.entries[index];
    let generation = entry.generation;
    let mut about = String::with_capacity(entry.source.len() + entry.mime_summary.len() + 24);
    write_clipboard_about_into(
        &entry.source,
        &entry.mime_summary,
        entry.total_bytes,
        &mut about,
    );
    let about = Rc::new(about);
    let clip_row = Rc::clone(clip);
    let fill = if current {
        palette().group
    } else {
        Color::TRANSPARENT
    };
    Row(
        Modifier::empty()
            .fill_max_width()
            .height(CLIPBOARD_ROW_H)
            .background(fill)
            .rounded_corners(radius::ROW)
            .padding_symmetric(space::S, 0.0),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::XS))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let p = palette();
            let clip_text = Rc::clone(&clip_row);
            let about_text = Rc::clone(&about);
            Column(
                Modifier::empty().weight(1.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                move || {
                    Label(
                        clip_text.entries[index].preview.clone(),
                        text(p.label, size::BODY),
                        Modifier::empty(),
                    );
                    Label(
                        (*about_text).clone(),
                        text(p.label_secondary, size::SMALL),
                        Modifier::empty(),
                    );
                },
            );
            let run = Rc::clone(&shared);
            if !current {
                let mut use_tag = String::with_capacity(32);
                write_prefixed_u64_into(&mut use_tag, "clipboard:use:", generation);
                PushButton(use_tag, "Use".into(), ButtonKind::Normal, true, move || {
                    run.borrow_mut()
                        .actions
                        .push(UiAction::SelectClipboardEntry(generation));
                });
            } else if let Some(binding) = container {
                PushButton(
                    "clipboard:send:current".into(),
                    "Send".into(),
                    ButtonKind::Normal,
                    true,
                    move || {
                        run.borrow_mut()
                            .actions
                            .push(UiAction::ApproveClipboard(binding, generation));
                    },
                );
            }
            let delete = Rc::clone(&shared);
            let mut tag = String::with_capacity(36);
            write_prefixed_u64_into(&mut tag, "clipboard:delete:", generation);
            IconButton(
                tag,
                "Delete".into(),
                Symbol::Close,
                false,
                true,
                move || {
                    delete
                        .borrow_mut()
                        .actions
                        .push(UiAction::DeleteClipboardEntry(generation));
                },
            );
        },
    );
}

const BANNER_W: f32 = 344.0;
const SHOW_W: f32 = 80.0;

#[composable(no_skip)]
fn Notifications(shared: &Shared, s: &UiShared) {
    let x = s.desktop.screen_w - BANNER_W - 2.0 * GAP;
    let mut y = TOP_BAR_H + 2.0 * GAP;
    let mut place = |height: f32| {
        let rect = Rect {
            x,
            y,
            width: BANNER_W,
            height,
        };
        y += height + 2.0 * GAP;
        rect
    };
    // A program can still show its own question, so these panels stay beside its window.
    let end_panels = crate::session_end::panels();
    if !end_panels.is_empty() {
        let ends: Vec<_> = end_panels
            .into_iter()
            .map(|(panel, view)| {
                let mut body = String::with_capacity(view.lines.len().min(6) * 48);
                write_end_lines_joined_into(&view.lines, 6, &mut body);
                let rows: usize = if body.is_empty() {
                    0
                } else {
                    body.split('\n').map(banner_rows).sum()
                };
                (
                    panel,
                    Rc::new((view, body)),
                    64.0 + 17.0 * rows as f32 + 34.0,
                )
            })
            .collect();
        let height: f32 = ends.iter().map(|end| end.2 + 2.0 * GAP).sum();
        let (ends_x, mut ends_y) = ends_corner(&s.desktop, height - 2.0 * GAP);
        let usual = (ends_x, ends_y) == (x, TOP_BAR_H + 2.0 * GAP);
        for (panel, data, height) in ends {
            let shared = Rc::clone(shared);
            let rect = if usual {
                place(height)
            } else {
                Rect {
                    x: ends_x,
                    y: ends_y,
                    width: BANNER_W,
                    height,
                }
            };
            ends_y += height + 2.0 * GAP;
            cranpose::key(panel, move || {
                let shared = Rc::clone(&shared);
                let data = Rc::clone(&data);
                Banner(end_tag(panel, "__session_end"), rect, move || {
                    EndPanel(&shared, panel, &data);
                });
            });
        }
    }
    for panel in crate::ended_programs::panels() {
        let rect = place(64.0 + 17.0 * banner_rows(&panel.text) as f32 + 34.0);
        let shared = Rc::clone(shared);
        let panel_id = panel.id;
        let panel = Rc::new(panel);
        cranpose::key(("ended", panel_id), move || {
            let (shared, panel) = (Rc::clone(&shared), Rc::clone(&panel));
            let mut banner_name = String::with_capacity(28);
            write_prefixed_u64_into(&mut banner_name, "__ended:", panel_id);
            Banner(banner_name, rect, move || EndedPanel(&shared, &panel));
        });
    }
    if s.desktop.has_popover() && s.desktop.launcher.is_none() {
        return;
    }
    if !s.desktop.toast_text.is_empty() {
        let toast = s.desktop.toast_text.clone();
        let height = 42.0 + 17.0 * banner_rows(&toast).min(5) as f32;
        Banner("__toast".into(), place(height), move || {
            Message(Symbol::Info, "CranOS".into(), toast.clone());
        });
    }
    let waiting = crate::win_agent_host::pending_launches();
    if !waiting.is_empty() {
        let height = 40.0 + 32.0 * waiting.len().min(4) as f32;
        let shared = Rc::clone(shared);
        let waiting = Rc::new(waiting);
        Banner("__windows_launches".into(), place(height), move || {
            WaitingApps(&shared, Rc::clone(&waiting));
        });
    }
    if let Some(warning) = crate::svm_uefi::active_temp_disk_warning() {
        let shared = Rc::clone(shared);
        let id = warning.overlay_id;
        let title = String::from(warning.title());
        let mut about = warning.summary_line();
        let scope = warning.scope_line();
        about.reserve(1 + scope.len());
        about.push(' ');
        about.push_str(&scope);
        let copy = Rc::new((title, about));
        Banner("__windows_temp_disk".into(), place(136.0), move || {
            let shared = Rc::clone(&shared);
            let copy = Rc::clone(&copy);
            Column(
                Modifier::empty().fill_max_size(),
                ColumnSpec::default(),
                move || {
                    let copy = Rc::clone(&copy);
                    Box(
                        Modifier::empty().fill_max_width().weight(1.0),
                        BoxSpec::default(),
                        move || {
                            Message(Symbol::Drive, copy.0.clone(), copy.1.clone());
                        },
                    );
                    let dismiss =
                        Rc::new(act(&shared, UiAction::DismissWindowsTempDiskWarning(id)));
                    Row(
                        Modifier::empty()
                            .fill_max_width()
                            .padding_each(0.0, 0.0, space::M, 10.0),
                        RowSpec::default().horizontal_arrangement(LinearArrangement::End),
                        move || {
                            let dismiss = Rc::clone(&dismiss);
                            PushButton(
                                "notice:dismiss".into(),
                                "Dismiss".into(),
                                ButtonKind::Normal,
                                true,
                                move || dismiss(),
                            );
                        },
                    );
                },
            );
        });
    }
    crate::notices::Banners(shared, &s.desktop, y);
}

fn ends_corner(d: &DesktopState, height: f32) -> (f32, f32) {
    let common = d
        .visible_rects()
        .into_iter()
        .find(|window| window.0 == AppId::Guest);
    let common = common.map(|(_, r)| Area {
        x: r.x,
        y: TOP_BAR_H + r.y,
        w: r.w,
        h: r.h,
    });
    let gap = 2.0 * GAP;
    let desk = Area {
        x: gap,
        y: TOP_BAR_H + gap,
        w: d.screen_w - 2.0 * gap,
        h: d.screen_h - TOP_BAR_H - DOCK_AREA_H - gap,
    };
    panel_corner(
        desk,
        (BANNER_W, height),
        crate::session_end::question_place(common),
    )
}

fn banner_rows(line: &str) -> usize {
    shell_banner_rows(parts::text_width(line, size::BODY), BANNER_W)
}

fn end_tag(panel: u64, name: &str) -> String {
    let mut out = String::with_capacity(name.len() + 24);
    write_end_tag_into(panel, crate::session_end::SESSION, name, &mut out);
    out
}

#[composable(no_skip)]
fn EndPanel(shared: &Shared, panel: u64, data: &Rc<(View, String)>) {
    let shared = Rc::clone(shared);
    let data = Rc::clone(data);
    Column(
        Modifier::empty().fill_max_size(),
        ColumnSpec::default(),
        move || {
            let msg_data = Rc::clone(&data);
            let symbol = end_symbol(data.0.goal);
            Box(
                Modifier::empty().fill_max_width().weight(1.0),
                BoxSpec::default(),
                move || {
                    Message(symbol, msg_data.0.title.clone(), msg_data.1.clone());
                },
            );
            let shared = Rc::clone(&shared);
            let btn_data = Rc::clone(&data);
            Row(
                Modifier::empty()
                    .fill_max_width()
                    .padding_each(0.0, 0.0, space::M, 10.0),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                move || {
                    Box(Modifier::empty().weight(1.0), BoxSpec::default(), || {});
                    if let Some(name) = &btn_data.0.show {
                        let show = act(&shared, UiAction::ShowWaiting(panel));
                        let mut label = String::with_capacity(5 + name.len());
                        write_prefixed_str_into("Show ", name, &mut label);
                        let fits = parts::text_width(&label, size::BODY) <= SHOW_W;
                        if !fits {
                            label.clear();
                            label.push_str("Show");
                        }
                        PushButton(
                            end_tag(panel, "session-end:show"),
                            label,
                            ButtonKind::Normal,
                            true,
                            show,
                        );
                    }
                    if let Some(label) = btn_data.0.cancel {
                        let cancel = act(&shared, UiAction::CancelEnd(panel));
                        let tag = end_tag(panel, "session-end:cancel");
                        PushButton(tag, label.into(), ButtonKind::Normal, true, cancel);
                    }
                    if let Some(label) = btn_data.0.anyway {
                        let anyway = act(&shared, UiAction::EndAnyway(panel));
                        let tag = end_tag(panel, "session-end:anyway");
                        PushButton(tag, label.into(), ButtonKind::Destructive, true, anyway);
                    }
                },
            );
        },
    );
}

#[composable(no_skip)]
fn EndedPanel(shared: &Shared, shown: &Rc<crate::ended_programs::Shown>) {
    let shared = Rc::clone(shared);
    let shown = Rc::clone(shown);
    Column(
        Modifier::empty().fill_max_size(),
        ColumnSpec::default(),
        move || {
            let (panel, button) = (shown.id, shown.button);
            let msg_shown = Rc::clone(&shown);
            Box(
                Modifier::empty().fill_max_width().weight(1.0),
                BoxSpec::default(),
                move || {
                    Message(
                        Symbol::Info,
                        msg_shown.title.clone(),
                        msg_shown.text.clone(),
                    );
                },
            );
            let shared = Rc::clone(&shared);
            Row(
                Modifier::empty()
                    .fill_max_width()
                    .padding_each(0.0, 0.0, space::M, 10.0),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                move || {
                    Box(Modifier::empty().weight(1.0), BoxSpec::default(), || {});
                    let close = act(&shared, UiAction::CloseEnded(panel));
                    let mut close_tag = String::with_capacity(32);
                    write_prefixed_u64_into(&mut close_tag, "ended:close:", panel);
                    PushButton(close_tag, "Close".into(), ButtonKind::Normal, true, close);
                    if let Some(button) = button {
                        let open = act(&shared, UiAction::OpenAgain(panel));
                        let mut open_tag = String::with_capacity(32);
                        write_prefixed_u64_into(&mut open_tag, "ended:open:", panel);
                        PushButton(open_tag, button.into(), ButtonKind::Primary, true, open);
                    }
                },
            );
        },
    );
}

#[composable]
fn Message(symbol: Symbol, title: String, body: String) {
    let copy = Rc::new((title, body));
    Row(
        Modifier::empty()
            .fill_max_size()
            .padding_symmetric(space::M, 11.0),
        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::M)),
        move || {
            let p = palette();
            parts::RoundSymbol(symbol, true, 32.0);
            let copy = Rc::clone(&copy);
            Column(
                Modifier::empty().weight(1.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                move || {
                    Label(
                        copy.0.clone(),
                        strong(p.label, size::BODY),
                        Modifier::empty(),
                    );
                    Text(copy.1.clone(), Modifier::empty(), text(p.label, size::BODY));
                },
            );
        },
    );
}

#[composable(no_skip)]
fn WaitingApps(shared: &Shared, waiting: Rc<Vec<(cranos_runtime::win_lifecycle::RunId, String)>>) {
    let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let shared = Rc::clone(shared);
    Column(
        Modifier::empty()
            .fill_max_size()
            .vertical_scroll(scroll, false)
            .padding_symmetric(space::M, 10.0),
        ColumnSpec::default(),
        move || {
            let p = palette();
            let title = match crate::svm_uefi::windows_base::state() {
                State::Ready => "Opening",
                _ => "CranOS prepares Windows",
            };
            Label(
                title.into(),
                strong(p.label, size::BODY),
                Modifier::empty().height(22.0),
            );
            for (idx, (run, _)) in waiting.iter().enumerate() {
                let cancel = Rc::new(act(&shared, UiAction::CancelWindowsLaunch(*run)));
                let waiting_row = Rc::clone(&waiting);
                Row(
                    Modifier::empty().fill_max_width().height(32.0),
                    RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                    move || {
                        Label(
                            waiting_row[idx].1.clone(),
                            text(p.label_secondary, size::BODY),
                            Modifier::empty().weight(1.0),
                        );
                        let cancel = Rc::clone(&cancel);
                        PushButton(
                            String::new(),
                            "Cancel".into(),
                            ButtonKind::Normal,
                            true,
                            move || cancel(),
                        );
                    },
                );
            }
        },
    );
}

#[composable(no_skip)]
fn SnapPreview(zone: SnapZone, d: &DesktopState) {
    let p = palette();
    let r = zone.rect_for(d.workspace_w(), d.workspace_h());
    let config = WindowConfig::borderless("__snap_preview", r.w, r.h)
        .with_position(r.x, TOP_BAR_H + r.y)
        .with_transparent(true)
        .with_shadow(false)
        .with_level(WindowLevel::AlwaysOnTop)
        .with_focus(WindowFocus::Never);
    Box(
        Modifier::empty()
            .window(config)
            .size_points(r.w, r.h)
            .background(p.accent.with_alpha(0.18))
            .rounded_corners(radius::WINDOW)
            .border(
                2.0,
                p.accent.with_alpha(0.8),
                RoundedCornerShape::uniform(radius::WINDOW),
            ),
        BoxSpec::default(),
        || {},
    );
}

/// Name of a guest window in the dock and in the menus.
pub fn guest_name(task: &V2DockTask) -> String {
    let mut out = String::with_capacity(task.app_label.len() + task.title.len() + 5);
    write_guest_name_into(&mut out, &task.app_label, &task.title);
    out
}

/// Programs with a unique name for each one.
pub fn named_programs(shown: impl Fn(&Entry) -> bool) -> Vec<(Entry, String)> {
    let programs: Vec<Entry> = crate::applications::entries()
        .into_iter()
        .filter(shown)
        .collect();
    if programs.len() <= 1 {
        return programs
            .into_iter()
            .map(|item| {
                let label = item.name.clone();
                (item, label)
            })
            .collect();
    }
    let mut dups = ShellDupBitset::new(programs.len());
    mark_duplicate_names_in(
        &programs,
        |item| item.name.as_str(),
        |idx, dup| {
            dups.set(idx, dup);
        },
    );
    let mut out = Vec::with_capacity(programs.len());
    for (idx, item) in programs.into_iter().enumerate() {
        let label = if dups.is_set(idx) {
            let mut s = String::with_capacity(item.name.len() + 24);
            write_numbered_program_name_into(
                &mut s,
                &item.name,
                item.status.run.unwrap_or(item.status.handle),
            );
            s
        } else {
            item.name.clone()
        };
        out.push((item, label));
    }
    out
}

pub fn running_programs() -> Vec<(Entry, String)> {
    named_programs(|item| item.status.run.is_some())
}

pub fn program_icon(entry: &Entry) -> AppIcon {
    if entry.kind == "Monitor" {
        AppIcon::Monitor
    } else {
        AppIcon::Letter(entry.name.clone())
    }
}

/// Icon of a built-in app.
pub fn app_icon(id: AppId) -> AppIcon {
    match id {
        AppId::Chat => AppIcon::Chat,
        AppId::Kiwix => AppIcon::Library,
        AppId::Files => AppIcon::Files,
        AppId::Editor => AppIcon::Editor,
        AppId::Web => AppIcon::Web,
        AppId::Models => AppIcon::Models,
        AppId::Triage => AppIcon::Settings,
        AppId::Terminal => AppIcon::Terminal,
        AppId::ComposeApp => AppIcon::Scripts,
        AppId::Guest => AppIcon::Containers,
        AppId::CranVr => AppIcon::Headset,
    }
}

struct Drawing {
    picture: cranos_shell::wallpaper::Picture,
    size: (u32, u32),
    pixels: Vec<u8>,
    columns: Vec<Vec<cranos_shell::wallpaper::Column>>,
    done: usize,
}

impl Drawing {
    const STEP: usize = 1 << 18;

    fn new(look: cranos_shell::theme::Appearance, size: (u32, u32)) -> Self {
        let picture = cranos_shell::wallpaper::Picture::new(look, size.0, size.1);
        let pixels = vec![0u8; picture.row_bytes() * size.1 as usize];
        Self {
            picture,
            size,
            pixels,
            columns: Vec::new(),
            done: 0,
        }
    }

    fn draw(&mut self, rows: usize) {
        let (picture, row) = (&self.picture, self.picture.row_bytes());
        let first = self.done;
        self.done = (first + rows).min(self.size.1 as usize);
        let rows = self.done - first;
        let workers = crate::smp::physical_cores().clamp(1, 16);
        // The pooled cores must not allocate.
        if self.columns.len() < workers {
            self.columns.resize_with(workers, || picture.columns());
        }
        let (out, columns) = (
            self.pixels.as_mut_ptr() as usize,
            self.columns.as_mut_ptr() as usize,
        );
        crate::smp::parallel_run(workers, &|worker, total| {
            let (from, end) = shell_wallpaper_band_rows(first, rows, worker, total);
            // SAFETY: each worker has its own rows and its own columns, and `parallel_run` returns
            // after the last worker, while both vectors are alive.
            let (band, columns) = unsafe {
                (
                    core::slice::from_raw_parts_mut(
                        (out as *mut u8).add(from * row),
                        (end - from) * row,
                    ),
                    &mut *(columns as *mut Vec<cranos_shell::wallpaper::Column>).add(worker),
                )
            };
            picture.draw(from, band, columns);
        });
    }

    fn finish(mut self) -> Option<ImageBitmap> {
        self.draw(self.size.1 as usize);
        ImageBitmap::from_rgba8(self.size.0, self.size.1, self.pixels).ok()
    }

    async fn finish_in_steps(mut self) -> Option<ImageBitmap> {
        while self.done < self.size.1 as usize {
            self.draw(shell_wallpaper_step_rows(Self::STEP, self.size.0));
            delay(Duration::from_millis(1)).await;
        }
        self.finish()
    }
}

/// Wallpaper of the desktop. It is one picture in the size of the screen.
#[composable]
pub fn Wallpaper(width: f32, height: f32) {
    let look = cranos_shell::theme::appearance();
    let size = crate::cranpose_services_host::screen_pixels();
    let shown = cranpose::rememberMutableStateOf(|| (look, Drawing::new(look, size).finish()));
    LaunchedEffect(look, async move |_| {
        if shown.get_non_reactive().0 != look {
            delay(Duration::from_millis(1)).await;
            shown.set((look, Drawing::new(look, size).finish_in_steps().await));
        }
    });
    let picture = shown.get().1;
    Box(
        Modifier::empty().fill_max_size().draw_behind(move |scope| {
            if let Some(picture) = picture.clone() {
                let area = Rect {
                    x: 0.0,
                    y: 0.0,
                    width,
                    height,
                };
                scope.draw_image_at(area, picture, 1.0, None);
            }
        }),
        BoxSpec::default(),
        || {},
    );
}
