use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_dock_native_vr_storage_pass2_hotpath::compute_dock_icon_center_x;
use cranos_shell::menu::{MenuItem, menu_width};

use crate::dock_ui::plan::{DockPlan, dock_geom, find_dock_tag_position};
use crate::shell_ui::Shared;
use crate::ui::UiShared;

use super::icon::icon_menu_with_plan;
use super::overflow::overflow_menu;

/// The open menu of the dock: its name, its left edge and its commands.
pub fn open_menu(shared: &Shared, s: &UiShared) -> Option<(&'static str, f32, Vec<MenuItem>)> {
    let d = &s.desktop;
    let plan = DockPlan::of(s);
    let (name, x, items) = if let Some(tag) = &d.dock_menu {
        let (group_lens, hit_g, hit_idx) = find_dock_tag_position(&plan, d, tag)?;
        let center =
            compute_dock_icon_center_x(d.screen_w, &group_lens, hit_g, hit_idx, dock_geom())?;
        let items = icon_menu_with_plan(shared, plan, d, tag);
        (
            "__dock_menu",
            libm::roundf(center - menu_width(&items) * 0.5),
            items,
        )
    } else if d.dock_overflow_open {
        (
            "__dock_overflow",
            d.screen_w,
            overflow_menu(shared, plan, d),
        )
    } else {
        return None;
    };
    (!items.is_empty()).then_some((name, x, items))
}

pub(in crate::dock_ui) fn toggle_menu(shared: &Shared, tag: &str) {
    let has_menu = !icon_menu(shared, &shared.borrow(), tag).is_empty();
    let mut s = shared.borrow_mut();
    let next = (has_menu && s.desktop.dock_menu.as_deref() != Some(tag)).then(|| String::from(tag));
    s.desktop.close_popovers();
    s.desktop.dock_menu = next;
    s.notify();
}

fn icon_menu(shared: &Shared, s: &UiShared, tag: &str) -> Vec<MenuItem> {
    let d = &s.desktop;
    icon_menu_with_plan(shared, DockPlan::of(s), d, tag)
}
