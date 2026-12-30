use alloc::rc::Rc;
use alloc::vec::Vec;

use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::ShellMenuPathBuf;
use cranos_runtime::kernel_ui_compose_shell_files_hotpath::{
    ShellBarSlotKind, shell_menu_popover_top,
};
use cranos_shell::calendar;
use cranos_shell::menu::{MenuItem, menu_height};
use cranos_ui_host::shell_model::place_calendar_popover;
use cranpose::prelude::*;

use super::super::bar::{bar_slots, slot_is_open};
use super::super::chrome::{Front, MenuPopover, Popover, change, open_settings};
use super::super::control_center::ControlCenter;
use super::super::notifications::{Notifications, SnapPreview};
use super::super::panels::{ClipboardPanel, EndDialog};
use super::container::container_menu;
use super::edit::{edit_menu, file_menu};
use super::host::{HostMenu, host_entries, host_menu};
use super::system::{app_menu, desktop_menu, system_menu};
use super::window::window_menu;
use crate::desktop::{DOCK_AREA_H, TOP_BAR_H};
use crate::system_ui::SystemTab;
use crate::ui::UiHandle;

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
                ShellBarSlotKind::File => ("__file_menu", file_menu(&shared, &s, &front)),
                ShellBarSlotKind::Edit => ("__edit_menu", edit_menu(&shared, &s)),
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
        let cal = place_calendar_popover(screen.width, calendar::WIDTH, calendar::HEIGHT);
        let place = Rect {
            x: cal.x,
            y: cal.y,
            width: cal.width,
            height: cal.height,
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
