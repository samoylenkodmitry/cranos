use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_sysui_fs_intents_hotpath::{collect_unique_zone_regions, join2, join3};
use cranos_runtime::time_zone::{ClockStyle, Zone};

use crate::system_config::ConfigChange;
use crate::system_ui::shell::Rows;
use crate::ui::UiAction;
use crate::ui_kit::{Choice, PopUp, Shared, act, choice, open_choices};

/// The tag of the choice of the city.
pub const TIME_ZONE: &str = "time:zone";

pub(in crate::system_ui) fn zone_choices(shared: &Shared) -> Vec<Choice> {
    let chosen = crate::system_config::time().zone;
    let set = |zone| act(shared, UiAction::UpdateConfig(ConfigChange::SetZone(zone)));
    let found = crate::local_time::found_zone();
    let none = found.map_or_else(
        || String::from("Not set, the clock shows UTC"),
        |zone| join3("Automatic (", &zone.city(), ")"),
    );
    let mut region_stack = [""; 32];
    let mut region_overflow = Vec::new();
    let region_count = collect_unique_zone_regions(&mut region_stack, &mut region_overflow);
    let regions: &[&str] = if region_overflow.is_empty() {
        &region_stack[..region_count]
    } else {
        &region_overflow
    };
    let mut lines = Vec::with_capacity(regions.len() + 3);
    lines.push(choice(none, chosen.is_none(), set(None)));
    if let Some(zone) = chosen.filter(|zone| *zone != Zone::UTC) {
        lines.push(choice(zone.city(), true, || {}));
    }
    for &region in regions {
        let sh = Rc::clone(shared);
        lines.push(choice(join2(region, "…"), false, move || {
            let mut cities = Vec::new();
            for zone in Zone::all() {
                if zone.region() == region {
                    cities.push((zone.city(), zone));
                }
            }
            cities.sort_by(|a, b| a.0.cmp(&b.0));
            let set = |zone| {
                act(
                    &sh,
                    UiAction::UpdateConfig(ConfigChange::SetZone(Some(zone))),
                )
            };
            let mut city_choices = Vec::with_capacity(cities.len());
            for (city, zone) in cities {
                city_choices.push(choice(city, chosen == Some(zone), set(zone)));
            }
            open_choices(&sh, city_choices);
        }));
    }
    lines.push(choice(
        "UTC",
        chosen == Some(Zone::UTC),
        set(Some(Zone::UTC)),
    ));
    lines
}

pub(super) fn date_rows(shared: &Shared) {
    let rows = Rows::default();
    let time = crate::system_config::time();
    let detail = match (time.zone, crate::local_time::found_zone()) {
        (Some(_), _) => "",
        (None, Some(_)) => "CranOS uses the time zone of the Linux system on this computer.",
        (None, None) if crate::local_time::zones_differ() => {
            "The Linux systems on this computer have different time zones. Choose your city."
        }
        (None, None) => "Choose your city.",
    };
    let sh = Rc::clone(shared);
    rows.row("Time zone", detail, move || {
        PopUp(&sh, TIME_ZONE, "Time zone", zone_choices(&sh));
    });
    let hours = time.clock == ClockStyle::Hours24;
    let next = if hours {
        ClockStyle::Hours12
    } else {
        ClockStyle::Hours24
    };
    rows.switch_static(
        "time:24h",
        "24-hour clock",
        "",
        hours,
        act(shared, UiAction::UpdateConfig(ConfigChange::SetClock(next))),
    );
    let turn = UiAction::UpdateConfig(ConfigChange::SetNetworkTime(!time.network));
    rows.switch_static(
        "time:network",
        "Set the time from the network",
        &crate::local_time::source_text(),
        time.network,
        act(shared, turn),
    );
}
