use alloc::borrow::Cow;
use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    ShellBarSlotBuf, ShellBarSlotEntry, ShellBarSlotKind, shell_bar_slot_static_tag,
    shell_bar_title_cow, write_shell_bar_slot_tag_into,
};
use cranos_shell::icons::Symbol;
use cranos_shell::shell::{self as parts, BarSymbol, BarText};
use cranos_shell::theme::palette;
use cranos_ui_host::shell_model::{BAR_PAD, bar_menu_for_slot_kind};
use cranpose::prelude::*;

use super::super::chrome::{Front, Shared};
use super::status::BarStatus;
use crate::desktop::{AppId, DesktopState, InputTarget, TOP_BAR_H};
use crate::ui::{UiHandle, UiShared};

pub(in super::super) fn bar_slots(s: &UiShared, front: &Front<'_>) -> ShellBarSlotBuf {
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
    if let Front::Builtin(id) = front {
        if matches!(id, AppId::Files | AppId::Editor) {
            slots.push_static(ShellBarSlotKind::File, "File", x);
            x += parts::bar_text_width("File", false);
        }
        if InputTarget::has_fields(*id) {
            slots.push_static(ShellBarSlotKind::Edit, "Edit", x);
            x += parts::bar_text_width("Edit", false);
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

pub(in super::super) fn slot_is_open(d: &DesktopState, kind: ShellBarSlotKind) -> bool {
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
