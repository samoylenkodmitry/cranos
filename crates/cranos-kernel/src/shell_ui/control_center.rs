//! Control Center popover tiles, battery/brightness/sound groups, and power actions.

use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec;

use cranos_runtime::battery;
use cranos_runtime::compose_shell_files_hotpath::{write_ipv4_into, write_perf_facts_into};
use cranos_runtime::kernel_gpubridge_shell_files_drv_bld_hotpath::{
    shell_control_center_height, shell_power_profile_index,
};
use cranos_runtime::session_end::Goal;
use cranos_runtime::ui_frame_hotpath::write_percent_into;
use cranos_shell::controls::{ButtonKind, IconButton, Label, PushButton, Segments, Slider};
use cranos_shell::icons::Symbol;
use cranos_shell::shell::ControlTile;
use cranos_shell::theme::{palette, radius, size, space, strong, text};
use cranos_ui_host::shell_model::{
    BATTERY_GROUP_H, BRIGHTNESS_GROUP_H, CONTROL_CENTER_H, GAP, place_control_center,
};
use cranpose::prelude::*;

use super::bar::{link_symbol, model_activity};
use super::chrome::{Popover, Shared, act, open_settings};
use super::panels::RESTART;
use crate::desktop::{AppId, LayoutMode, TOP_BAR_H};
use crate::system_ui::SystemTab;
use crate::ui::{UiAction, UiShared};

struct ControlCenterText {
    network: String,
    model: String,
    heat: String,
    facts: String,
}

#[composable(no_skip)]
pub(super) fn ControlCenter(shared: &Shared, s: &UiShared) {
    use crate::gpu_status::GpuStatus;
    let d = &s.desktop;
    let supply = crate::battery::supply();
    let brightness = crate::brightness::percent();
    let h = shell_control_center_height(
        CONTROL_CENTER_H,
        supply.is_some(),
        BATTERY_GROUP_H,
        brightness.is_some(),
        BRIGHTNESS_GROUP_H,
        d.screen_h,
        TOP_BAR_H,
        GAP,
    );
    let cc = place_control_center(d.screen_w, h);
    let place = Rect {
        x: cc.x,
        y: cc.y,
        width: cc.width,
        height: cc.height,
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
