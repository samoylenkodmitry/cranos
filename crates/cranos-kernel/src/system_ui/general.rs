use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::idle::IdleConfig;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::append_after_minutes_into;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{collect_unique_zone_regions, join2, join3};
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    append_memory_gb_rounded_into, format_prefixed_str_stack,
};
use cranos_runtime::system_config::BootApp;
use cranos_runtime::time_zone::{ClockStyle, Zone};
use cranos_runtime::ui_frame_hotpath::{write_cores_summary_into, write_ipv4_into};
use cranos_shell::appearance::LookPicker;
use cranos_shell::controls::{Badge, ButtonKind, Group, Note, PushButton, SectionTitle, Segments};
use cranos_shell::theme::{palette, space};
use cranpose::prelude::*;

use crate::desktop::ALL_APPS;
use crate::system_config::ConfigChange;
use crate::ui::UiAction;
use crate::ui_kit::{Choice, PopUp, Shared, act, choice, edit, open_choices};

use super::shell::{Rows, SystemTab, SystemViewProps, button, title};

pub(super) fn appearance_page(props: &SystemViewProps, shared: &Shared) {
    title(SystemTab::Appearance, || {});
    let shared = Rc::clone(shared);
    LookPicker(props.cfg.look, move |look| {
        act(&shared, UiAction::UpdateConfig(ConfigChange::SetLook(look)))()
    });
}

pub(super) fn general_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    title(SystemTab::General, || {});
    let p_info = Rc::clone(props);
    Group(move || {
        let sys = &p_info.sys;
        let rows = Rows::default();
        rows.value("CranOS", crate::VERSION);
        rows.value("Processor", sys.cpu_brand.trim());
        let mut cores = String::with_capacity(32);
        write_cores_summary_into(&mut cores, sys.physical_cores, sys.logical_cores);
        rows.value("Cores", cores);
        let mut mem = String::with_capacity(16);
        append_memory_gb_rounded_into(&mut mem, sys.ram_mib);
        rows.value("Memory", mem);
        rows.value("Screen", sys.gop_res.as_str());
        if let Some(address) = sys.link.as_ref().and_then(|link| link.address) {
            let mut ip = String::with_capacity(16);
            write_ipv4_into(&mut ip, address);
            rows.value("Address", ip);
        }
    });
    SectionTitle("Date and Time".into());
    let sh = Rc::clone(shared);
    Group(move || date_rows(&sh));
    SectionTitle("Performance and Access".into());
    let (p_perf, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let (p_seg, sh2) = (Rc::clone(&p_perf), Rc::clone(&sh));
        rows.row(
            "Performance",
            "Quiet lowers the heat. Turbo keeps the highest speed.",
            move || {
                let names = ["Auto", "Quiet", "Turbo"];
                let at = names
                    .iter()
                    .position(|n| p_seg.power_label.eq_ignore_ascii_case(n))
                    .unwrap_or(usize::MAX);
                let sh = Rc::clone(&sh2);
                Segments(
                    "settings:power".into(),
                    names.map(String::from).to_vec(),
                    at,
                    move |index| {
                        act(&sh, UiAction::SetPowerProfile(names[index.min(2)]))();
                    },
                );
            },
        );
        rows.switch_static(
            "settings:ring0",
            "Allow programs in kernel mode",
            "A script or a tool can then run without protection. Keep it off for programs of other people.",
            p_perf.ring0_unlocked,
            act(&sh, UiAction::ToggleRing0),
        );
    });
    SectionTitle("Open at Startup".into());
    let (p_cfg, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let mut tag_buf = [0u8; 48];
        for id in ALL_APPS {
            let Some(app) = id.to_builtin_boot_app().map(BootApp::Builtin) else {
                continue;
            };
            let on = p_cfg.cfg.boot_on_start(&app);
            let action = UiAction::UpdateConfig(ConfigChange::SetBootOnStart { app, enabled: !on });
            let lower = id.dock_label_lower();
            if let Some(tag) = format_prefixed_str_stack("startup:", lower, &mut tag_buf) {
                rows.switch(tag, id.name(), "", on, act(&sh, action));
            } else {
                let tag = join2("startup:", lower);
                rows.switch(&tag, id.name(), "", on, act(&sh, action));
            }
        }
    });
    Note(
        "Linux and Windows apps have their own switch under Applications and Containers.".into(),
        palette().label_secondary,
    );
}

pub(super) fn lock_page(shared: &Shared) {
    use crate::lock_screen::{Task, has_password};
    title(SystemTab::LockScreen, || {});
    let (locks, sh) = (has_password(), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let detail = if locks {
            "CranOS asks for it at each start and after each lock."
        } else {
            "Without a password every person at this computer can use the desktop."
        };
        let sh2 = Rc::clone(&sh);
        rows.row("Password", detail, move || {
            if locks {
                button(
                    &sh2,
                    "lock:change",
                    "Change…",
                    ButtonKind::Normal,
                    UiAction::Password(Task::Change),
                );
                Spacer(Modifier::empty().width(space::S));
                button(
                    &sh2,
                    "lock:remove",
                    "Remove…",
                    ButtonKind::Normal,
                    UiAction::Password(Task::Remove),
                );
            } else {
                button(
                    &sh2,
                    "lock:set",
                    "Set Password…",
                    ButtonKind::Primary,
                    UiAction::Password(Task::Set),
                );
            }
        });
        if let Some((state, detail)) = crate::vm_snapshot_store::close::progress() {
            rows.row("Memory from before the password", detail, move || {
                Badge(state.into(), palette().label_secondary)
            });
        }
        old_memory_row(&rows, &sh);
        if locks {
            let sh2 = Rc::clone(&sh);
            let keys =
                crate::shell_ui::shortcut(&cranos_runtime::hotkeys::HotkeyAction::LockScreen);
            rows.row("Lock the screen", keys, move || {
                button(
                    &sh2,
                    "lock:now",
                    "Lock Now",
                    ButtonKind::Normal,
                    UiAction::LockScreen,
                );
            });
        }
    });
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        let idle = crate::system_config::idle();
        let set = |idle| UiAction::UpdateConfig(ConfigChange::SetIdle(idle));
        let sh2 = Rc::clone(&sh);
        rows.row("Turn the display off", "Sound and a full screen program keep it on. CranOS does not see a film without sound in a window.", move || {
            let mut choices = Vec::with_capacity(IdleConfig::MINUTES.len());
            for display_minutes in IdleConfig::MINUTES {
                let name = display_minutes.map_or_else(
                    || String::from("Never"),
                    |minutes| {
                        let mut s = String::with_capacity(20);
                        append_after_minutes_into(&mut s, u64::from(minutes));
                        s
                    },
                );
                choices.push(choice(name, idle.display_minutes == display_minutes, act(&sh2, set(IdleConfig { display_minutes, ..idle }))));
            }
            PopUp(&sh2, "idle:display", "Turn the display off", choices);
        });
        if locks && idle.display_minutes.is_some() {
            let next = act(
                &sh,
                set(IdleConfig {
                    lock: !idle.lock,
                    ..idle
                }),
            );
            rows.switch_static(
                "idle:lock",
                "Lock when the display turns off",
                "",
                idle.lock,
                next,
            );
        }
    });
    let ink = palette().label_secondary;
    for line in [
        "The lock screen takes keys only from this computer, not from the network. Open programs continue behind it.",
        "With a password CranOS encrypts the memory of the programs that you close and the prepared Windows. Your \
         files and the names of your programs are not encrypted. A person can start another system on this computer \
         and read them. A program with access to the raw disk can remove the password while the desktop is open.",
        "After you set a password, CranOS also encrypts the memory that it saved before. Then it overwrites the old \
         places. It does this while no program starts, and it can take some minutes. A drive can keep old data in \
         places that CranOS cannot reach. If you remove the password, a person with the disk can open the saved \
         memory.",
        "If you forget the password, start another system and remove the file EFI/cranos/LOCK.KEY from the EFI \
         partition. CranOS then asks for the old password before it opens the memory that it saved with it. You can \
         also delete this memory. The programs then start new, and their files stay.",
    ] {
        Note(line.into(), ink);
    }
}

fn old_memory_row(rows: &Rows, shared: &Shared) {
    use cranos_runtime::old_memory::{Answer, Question, names};
    let Some(programs) = crate::old_memory::programs().filter(|programs| !programs.is_empty())
    else {
        return;
    };
    let (names_text, sh) = (names(programs.iter()), Rc::clone(shared));
    let question = Rc::new(Question::about_all(programs));
    let detail = join3(&names_text, ". ", &question.text());
    rows.row("Memory that CranOS cannot open", detail, move || {
        if question.has_password() {
            let q_pw = Rc::clone(&question);
            let pw_act = edit(&sh, move |s| {
                s.actions.push(UiAction::OldMemory {
                    question: (*q_pw).clone(),
                    answer: Answer::TypePassword,
                });
            });
            PushButton(
                "lock:old".into(),
                "Type Old Password…".into(),
                ButtonKind::Normal,
                true,
                pw_act,
            );
            Spacer(Modifier::empty().width(space::S));
        }
        let q_del = Rc::clone(&question);
        let del_act = edit(&sh, move |s| {
            s.actions.push(UiAction::OldMemory {
                question: (*q_del).clone(),
                answer: Answer::Delete,
            });
        });
        PushButton(
            "lock:delete".into(),
            question.delete_button().into(),
            ButtonKind::Normal,
            true,
            del_act,
        );
    });
}

/// The tag of the choice of the city.
pub const TIME_ZONE: &str = "time:zone";
/// Tag of the page that installs programs.
pub const INSTALLER: &str = "settings:installer";
/// Tag of the page that shows the state of the computer.
pub const DIAGNOSTICS: &str = "settings:triage";

pub(super) fn zone_choices(shared: &Shared) -> Vec<Choice> {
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

fn date_rows(shared: &Shared) {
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
