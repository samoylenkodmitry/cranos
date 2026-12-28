use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::guest_keyboard::GuestLayouts;
use cranos_runtime::hotkeys::{HotkeyAction, HotkeyBinding, KEYBOARD_SWITCH, earlier_binding};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::append_quoted_earlier_hotkey_into;
use cranos_runtime::keyboard::{Layout, MAX_LAYOUTS};
use cranos_shell::controls::{
    ButtonKind, Group, IconButton, Note, PushButton, SectionTitle, Switch,
};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::palette;

use crate::system_config::ConfigChange;
use crate::ui::UiAction;
use crate::ui_kit::{Shared, act, choice, edit, open_choices};

use super::shell::{Rows, SystemTab, SystemViewProps, button, hint, title};

fn shortcut_row(
    rows: &Rows,
    all: &Rc<Vec<HotkeyBinding>>,
    idx: usize,
    recording: Option<&str>,
    shared: &Shared,
) {
    let Some(hotkey) = all.get(idx) else {
        return;
    };
    let active = recording == Some(hotkey.id.as_str());
    let detail = match earlier_binding(all, &hotkey.id) {
        _ if active => String::from("Press the new keys now. Escape keeps the old keys."),
        Some(first) => {
            let label = first.action.label();
            let mut s = String::with_capacity(56 + label.len());
            append_quoted_earlier_hotkey_into(&mut s, &label);
            s
        }
        None => String::new(),
    };
    let (sh, all_row) = (Rc::clone(shared), Rc::clone(all));
    rows.row(hotkey.action.label(), detail, move || {
        let Some(hotkey) = all_row.get(idx) else {
            return;
        };
        let id = hotkey.id.as_str();
        hint("In Linux apps");
        let all_t = Rc::clone(&all_row);
        let toggle = edit(&sh, move |s| {
            if let Some(h) = all_t.get(idx) {
                s.actions.push(UiAction::HotkeyToggleGuest(h.id.clone()));
            }
        });
        Switch(
            join2("shortcut:guest:", id),
            "Also in Linux apps".into(),
            hotkey.intercept_in_guest,
            toggle,
        );
        if active {
            button(
                &sh,
                join2("shortcut:cancel:", id),
                "Cancel",
                ButtonKind::Primary,
                UiAction::HotkeyCancelRecord,
            );
        } else {
            let all_r = Rc::clone(&all_row);
            let record = edit(&sh, move |s| {
                if let Some(h) = all_r.get(idx) {
                    s.actions.push(UiAction::HotkeyStartRecord(h.id.clone()));
                }
            });
            PushButton(
                join2("shortcut:record:", id),
                hotkey.chord.display_label(),
                ButtonKind::Normal,
                true,
                record,
            );
        }
        let all_rm = Rc::clone(&all_row);
        let remove = edit(&sh, move |s| {
            if let Some(h) = all_rm.get(idx) {
                s.actions
                    .push(UiAction::UpdateConfig(ConfigChange::RemoveHotkey(
                        h.id.clone(),
                    )));
            }
        });
        IconButton(
            join2("shortcut:remove:", id),
            "Remove the shortcut".into(),
            Symbol::Close,
            false,
            true,
            remove,
        );
    });
}

fn set_layouts(shared: &Shared, layouts: Vec<Layout>) -> impl Fn() + 'static {
    act(
        shared,
        UiAction::UpdateConfig(ConfigChange::SetKeyboardLayouts(layouts)),
    )
}

pub(super) fn keyboard_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let layouts = Rc::new(crate::keyboard::layouts());
    let (sh, list_add, full) = (
        Rc::clone(shared),
        Rc::clone(&layouts),
        layouts.len() >= MAX_LAYOUTS,
    );
    title(SystemTab::Keyboard, move || {
        let (sh_add, list_click) = (Rc::clone(&sh), Rc::clone(&list_add));
        let add = move || {
            let mut choices = Vec::with_capacity(Layout::all().size_hint().0);
            for layout in Layout::all() {
                if !list_click.contains(&layout) {
                    let mut next = Vec::with_capacity(list_click.len() + 1);
                    next.extend_from_slice(&list_click);
                    next.push(layout);
                    choices.push(choice(layout.name(), false, set_layouts(&sh_add, next)));
                }
            }
            open_choices(&sh_add, choices);
        };
        PushButton(
            "keyboard:add".into(),
            "Add Layout…".into(),
            ButtonKind::Normal,
            !full,
            add,
        );
    });
    let (sh, list) = (Rc::clone(shared), Rc::clone(&layouts));
    Group(move || {
        let rows = Rows::default();
        let last = list.len().saturating_sub(1);
        for (index, layout) in list.iter().enumerate() {
            let detail = if last > 0 && index == 0 {
                "Active after a start"
            } else {
                ""
            };
            let (sh, list_row, id) = (Rc::clone(&sh), Rc::clone(&list), layout.id());
            rows.row(layout.name(), detail, move || {
                let list_up = Rc::clone(&list_row);
                let move_up = edit(&sh, move |s| {
                    let mut next = (*list_up).clone();
                    next.swap(index, index.saturating_sub(1));
                    s.actions
                        .push(UiAction::UpdateConfig(ConfigChange::SetKeyboardLayouts(
                            next,
                        )));
                });
                let list_dn = Rc::clone(&list_row);
                let move_dn = edit(&sh, move |s| {
                    let mut next = (*list_dn).clone();
                    next.swap(index, (index + 1).min(last));
                    s.actions
                        .push(UiAction::UpdateConfig(ConfigChange::SetKeyboardLayouts(
                            next,
                        )));
                });
                let list_rm = Rc::clone(&list_row);
                let remove = edit(&sh, move |s| {
                    let mut rest = (*list_rm).clone();
                    rest.remove(index);
                    s.actions
                        .push(UiAction::UpdateConfig(ConfigChange::SetKeyboardLayouts(
                            rest,
                        )));
                });
                IconButton(
                    join2("keyboard:up:", id),
                    "Move up".into(),
                    Symbol::Up,
                    false,
                    index > 0,
                    move_up,
                );
                IconButton(
                    join2("keyboard:down:", id),
                    "Move down".into(),
                    Symbol::Down,
                    false,
                    index < last,
                    move_dn,
                );
                IconButton(
                    join2("keyboard:remove:", id),
                    "Remove the layout".into(),
                    Symbol::Close,
                    false,
                    last > 0,
                    remove,
                );
            });
        }
    });
    if layouts.iter().any(|layout| *layout != Layout::us()) {
        for (guest, text) in [
            (
                GuestLayouts::Us,
                "Some open Linux programs use the English (US) layout. They come from an older Linux image.",
            ),
            (
                GuestLayouts::Own,
                "Windows uses the layout of its own settings.",
            ),
        ] {
            if crate::live_window::has_guest(guest) {
                Note(text.into(), palette().label_secondary);
            }
        }
    }
    if layouts.len() < 2 {
        return;
    }
    SectionTitle("Change the Layout".into());
    let keys = Rc::new(props.cfg.effective_hotkeys());
    let (sh, p_rec) = (Rc::clone(shared), Rc::clone(props));
    Group(move || {
        if let Some(idx) = keys.iter().position(|hotkey| hotkey.id == KEYBOARD_SWITCH) {
            shortcut_row(
                &Rows::default(),
                &keys,
                idx,
                p_rec.hotkey_recording_id.as_deref(),
                &sh,
            );
        }
    });
    Note(
        "A click on the layout in the menu bar changes it too.".into(),
        palette().label_secondary,
    );
}

pub(super) fn shortcuts_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let sh = Rc::clone(shared);
    title(SystemTab::Shortcuts, move || {
        button(
            &sh,
            "shortcuts:reset",
            "Restore Defaults",
            ButtonKind::Normal,
            UiAction::UpdateConfig(ConfigChange::ResetHotkeys),
        );
    });
    let hotkeys = Rc::new(props.cfg.effective_hotkeys());
    let (sh, keys, p_rec) = (Rc::clone(shared), Rc::clone(&hotkeys), Rc::clone(props));
    Group(move || {
        let rows = Rows::default();
        for idx in 0..keys.len() {
            shortcut_row(&rows, &keys, idx, p_rec.hotkey_recording_id.as_deref(), &sh);
        }
    });
    Note(
        "Click the keys of a row to record new ones. A screenshot becomes a PNG file.".into(),
        palette().label_secondary,
    );
    let (_, apps, _) = crate::app_registry::snapshot();
    let mut free_vec = Vec::with_capacity(apps.len().min(16));
    for a in apps {
        if !hotkeys
            .iter()
            .any(|h| matches!(&h.action, HotkeyAction::LaunchApp(id) if *id == a.id))
        {
            free_vec.push(a);
            if free_vec.len() == 16 {
                break;
            }
        }
    }
    let free = Rc::new(free_vec);
    if free.is_empty() {
        return;
    }
    SectionTitle("Apps Without a Shortcut".into());
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        for (idx, app) in free.iter().enumerate() {
            let (sh, free_row) = (Rc::clone(&sh), Rc::clone(&free));
            rows.row(app.label.clone(), app.source.label(), move || {
                let Some(a) = free_row.get(idx) else {
                    return;
                };
                let free_btn = Rc::clone(&free_row);
                let add = edit(&sh, move |s| {
                    if let Some(a) = free_btn.get(idx) {
                        s.actions.push(UiAction::HotkeyAddApp(a.id.clone()));
                    }
                });
                PushButton(
                    join2("shortcut:add:", &a.id),
                    "Add Shortcut".into(),
                    ButtonKind::Normal,
                    true,
                    add,
                );
            });
        }
    });
}
