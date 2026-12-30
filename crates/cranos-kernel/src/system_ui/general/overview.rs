use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    append_memory_gb_rounded_into, format_prefixed_str_stack,
};
use cranos_runtime::system_config::BootApp;
use cranos_runtime::ui_frame_hotpath::{write_cores_summary_into, write_ipv4_into};
use cranos_shell::appearance::LookPicker;
use cranos_shell::controls::{Group, Note, SectionTitle, Segments};
use cranos_shell::theme::palette;

use crate::desktop::ALL_APPS;
use crate::system_config::ConfigChange;
use crate::system_ui::shell::{Rows, SystemTab, SystemViewProps, title};
use crate::ui::UiAction;
use crate::ui_kit::{Shared, act};

use super::time::date_rows;

/// Tag of the page that installs programs.
pub const INSTALLER: &str = "settings:installer";
/// Tag of the page that shows the state of the computer.
pub const DIAGNOSTICS: &str = "settings:triage";

pub(in crate::system_ui) fn appearance_page(props: &SystemViewProps, shared: &Shared) {
    title(SystemTab::Appearance, || {});
    let shared = Rc::clone(shared);
    LookPicker(props.cfg.look, move |look| {
        act(&shared, UiAction::UpdateConfig(ConfigChange::SetLook(look)))()
    });
}

pub(in crate::system_ui) fn general_page(props: &Rc<SystemViewProps>, shared: &Shared) {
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
