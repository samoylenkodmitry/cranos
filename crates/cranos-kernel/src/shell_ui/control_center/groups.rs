use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;

use cranos_runtime::battery;
use cranos_runtime::session_end::Goal;
use cranos_runtime::ui_frame_hotpath::write_percent_into;
use cranos_shell::controls::{ButtonKind, Label, PushButton, Segments, Slider};
use cranos_shell::icons::Symbol;
use cranos_shell::shell::ControlTile;
use cranos_shell::theme::{palette, size, space, text};
use cranpose::prelude::*;

use super::super::chrome::{Shared, act, open_settings};
use super::super::panels::RESTART;
use super::snapshot::ControlCenterSnapshot;
use super::widgets::{ControlGroup, SoundRow, TilePair};
use crate::desktop::AppId;
use crate::system_ui::SystemTab;
use crate::ui::UiAction;

#[composable(no_skip)]
pub(super) fn QuickTiles(shared: &Shared, snap: &Rc<ControlCenterSnapshot>) {
    let (net_click, ai_click) = (
        Rc::new(open_settings(shared, SystemTab::Network)),
        Rc::new(act(shared, UiAction::WinOpen(AppId::Models))),
    );
    let net_snap = Rc::clone(snap);
    let model_snap = Rc::clone(snap);
    let network_symbol = snap.network_symbol;
    let online = snap.online;
    let network_name = snap.network_name;
    let has_model = snap.has_model;
    TilePair(
        move || {
            let run = Rc::clone(&net_click);
            ControlTile(
                "control:network".into(),
                network_symbol,
                online,
                network_name.into(),
                net_snap.network.clone(),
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
                model_snap.model.clone(),
                move || run(),
            );
        },
    );
    let (gpu_click, tile_click) = (
        Rc::new(act(shared, UiAction::WinOpen(AppId::Models))),
        Rc::new(act(shared, UiAction::ToggleLayout)),
    );
    let gpu = snap.gpu;
    let gpu_on = snap.gpu_on;
    let tiled = snap.tiled;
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
}

#[composable(no_skip)]
pub(super) fn HardwareControls(shared: &Shared, snap: &Rc<ControlCenterSnapshot>) {
    if let Some(supply) = snap.supply {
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
    if let Some(percent) = snap.brightness {
        let bright = Rc::clone(shared);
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
    let sound = Rc::clone(shared);
    let audio = snap.audio;
    let mut vol_pct = String::with_capacity(8);
    write_percent_into(&mut vol_pct, u64::from(audio.volume_pct));
    ControlGroup("Sound".into(), vol_pct, move || {
        SoundRow(&sound, audio);
    });
    let power = Rc::clone(shared);
    let profile = snap.profile;
    ControlGroup("Performance".into(), snap.heat.clone(), move || {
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
    let spaces = Rc::clone(shared);
    let ws = snap.ws;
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
}

#[composable(no_skip)]
pub(super) fn PowerFooter(shared: &Shared, snap: &Rc<ControlCenterSnapshot>) {
    let p = palette();
    let facts_snap = Rc::clone(snap);
    let sleep = Rc::new(act(shared, UiAction::Sleep));
    let restart = Rc::new(act(shared, UiAction::AskEnd(RESTART)));
    let shut_down = Rc::new(act(shared, UiAction::AskEnd(Goal::PowerOff)));
    Row(
        Modifier::empty().fill_max_width(),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            Label(
                facts_snap.facts.clone(),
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
}
