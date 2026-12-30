use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::battery::{self, Battery, Flow, Supply};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::shell_battery_level_index;
use cranos_runtime::ui_frame_hotpath::{
    ModelActivityKind, write_model_activity_into, write_prefixed_u64_into,
};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{metric, palette, radius, space};
use cranpose::prelude::*;

use super::super::chrome::Shared;
use crate::llm_session::SessionPhase;
use crate::ui::UiShared;

pub(in super::super) fn model_activity(s: &UiShared) -> Option<String> {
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

pub(in super::super) fn link_symbol(link: Option<&crate::net::DesktopLink>) -> Symbol {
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

pub(super) fn battery_look(supply: Supply, battery: &Battery) -> (Symbol, Option<Color>) {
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
pub(super) fn TrayIcon(tray: cranpose::menu_host::HostTray, open: Option<u64>, shared: &Shared) {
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
