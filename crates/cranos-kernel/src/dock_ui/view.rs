use alloc::rc::Rc;
use alloc::vec::Vec;

use cranos_shell::shell::{self as parts, Dock, DockEvent, DockItem, DockSink, HoverLabel};
use cranpose::{WindowConfig, WindowFocus, WindowLevel, WindowModifierExt, prelude::*};

use crate::desktop::DOCK_AREA_H;
use crate::shell_ui::Shared;
use crate::system_config::ConfigChange;
use crate::ui::{UiAction, UiHandle};

use super::items::dock_groups;
use super::menus::toggle_menu;
use super::plan::DockPlan;
use super::program::kept_programs;

/// Dock at the bottom of the screen with the label of the icon under the pointer. A window that
/// reaches the bottom of the screen stays behind it.
#[composable]
pub fn DockArea(rev: u64, handle: UiHandle) {
    let _ = rev;
    let shared = handle.0;
    let hovered = cranpose::rememberMutableStateOf(|| None::<Rc<str>>);
    let (groups, screen, no_label) = {
        let s = shared.borrow();
        let d = &s.desktop;
        let no_label = d.dock_overflow_open || d.dock_menu.is_some() || d.dock_pull.is_some();
        (
            dock_groups(&shared, &s),
            Size::new(d.screen_w, d.screen_h),
            no_label,
        )
    };
    let (left, width) = place(&groups, screen);
    let top = screen.height - DOCK_AREA_H + (DOCK_AREA_H - parts::DOCK_H) * 0.5;
    let groups = Rc::new(groups);
    let label_groups = (!no_label).then(|| Rc::clone(&groups));
    let config = WindowConfig::borderless("__dock", width, parts::DOCK_H)
        .with_position(left, top)
        .with_transparent(true)
        .with_shadow(false)
        .with_level(WindowLevel::AlwaysOnTop)
        .with_focus(WindowFocus::Never);
    Box(
        Modifier::empty()
            .window(config)
            .size_points(width, parts::DOCK_H),
        BoxSpec::default(),
        move || {
            let shared = Rc::clone(&shared);
            let sink = DockSink::new(move |tag, event| match event {
                DockEvent::Hover(true) => {
                    if hovered.get_non_reactive().as_deref() != Some(tag) {
                        hovered.set(Some(Rc::from(tag)));
                    }
                }
                DockEvent::Hover(false) => {
                    if hovered.get_non_reactive().as_deref() == Some(tag) {
                        hovered.set(None);
                    }
                }
                DockEvent::Menu => toggle_menu(&shared, tag),
                DockEvent::Pull(places) => pull(&shared, tag, places),
                DockEvent::Drop { done } => end_pull(&shared, done),
            });
            Dock((*groups).clone(), sink);
        },
    );
    if let Some(groups) = label_groups {
        DockLabel(hovered, groups, left, screen.height - DOCK_AREA_H);
    }
}

fn place(groups: &[Vec<DockItem>], screen: Size) -> (f32, f32) {
    let icons = groups.iter().map(Vec::len).sum();
    let lines = groups.iter().filter(|g| !g.is_empty()).count() - 1;
    let width = parts::dock_width(icons, lines);
    (libm::roundf((screen.width - width) * 0.5), width)
}

#[composable]
fn DockLabel(
    hovered: MutableState<Option<Rc<str>>>,
    groups: Rc<Vec<Vec<DockItem>>>,
    left: f32,
    top: f32,
) {
    let Some((name, center)) = hovered
        .get()
        .and_then(|tag| parts::dock_label(&groups, &tag))
    else {
        return;
    };
    let (width, height) = parts::hover_label_size(&name);
    let config = WindowConfig::borderless("__dock_label", width, height)
        .with_position(
            libm::roundf(left + center - width * 0.5),
            top - height - 2.0,
        )
        .with_shadow(true)
        .with_level(WindowLevel::Overlay)
        .with_focus(WindowFocus::Never);
    Box(
        Modifier::empty()
            .window(config)
            .size_points(width, height)
            .test_tag("dock:label"),
        BoxSpec::default(),
        move || HoverLabel(name.clone()),
    );
}

fn pull(shared: &Shared, tag: &str, places: i32) {
    let mut s = shared.borrow_mut();
    let plan = DockPlan::of(&s);
    let last = plan.layout.vis_kept as i32 - 1;
    let kept = if s.desktop.dock_pull.is_some() {
        kept_programs()
    } else {
        plan.kept
    };
    let Some(from) = tag
        .strip_prefix("dock:")
        .and_then(|name| kept.iter().position(|program| program.matches_name(name)))
    else {
        return;
    };
    let onto = (from as i32 + places).clamp(0, last.max(0)) as usize;
    let next = kept[from].app().zip(kept[onto].app());
    if s.desktop.dock_pull != next {
        s.desktop.dock_pull = next;
        s.notify();
    }
}

fn end_pull(shared: &Shared, done: bool) {
    let mut s = shared.borrow_mut();
    let Some((app, onto)) = &s.desktop.dock_pull else {
        return;
    };
    if done && app != onto {
        let (app, onto) = (app.clone(), onto.clone());
        // The program stays at its new place until the settings have it.
        s.actions
            .push(UiAction::UpdateConfig(ConfigChange::MoveInDock {
                app,
                onto,
            }));
    } else {
        s.desktop.dock_pull = None;
    }
    s.notify();
}
