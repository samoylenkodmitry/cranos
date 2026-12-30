use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::app_model::{AppBackend, AppSource};
use cranos_runtime::intent::MediaType;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    append_open_file_detail_into, format_file_stop_tag_stack,
};
use cranos_shell::controls::{ButtonKind, Group, SectionTitle};

use crate::system_config::ConfigChange;
use crate::ui::UiAction;
use crate::ui_kit::{PopUp, Shared, act, choice};

use super::super::shell::{Rows, SystemTab, SystemViewProps, button, title};
use super::earlier_files::earlier_files_section;
use super::lists::{linux_apps_section, windows_apps_section};

pub(in crate::system_ui) fn apps_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let (profiles, apps, windows_ready) = crate::app_registry::snapshot();
    let sh = Rc::clone(shared);
    title(SystemTab::Apps, move || {
        button(
            &sh,
            "apps:rescan",
            "Rescan",
            ButtonKind::Normal,
            UiAction::RefreshApps(true),
        )
    });

    let (linux, mut windows): (Vec<_>, Vec<_>) = apps
        .into_iter()
        .filter(|a| matches!(a.source, AppSource::Linux | AppSource::Windows))
        .partition(|a| a.source == AppSource::Linux);
    windows.sort_by_key(|a| u8::from(a.backend != AppBackend::Windows11Vm));
    let linux = Rc::new(linux);
    let windows = Rc::new(windows);
    let profiles = Rc::new(profiles);

    default_programs_section(shared);
    open_files_section(shared);
    earlier_files_section(shared, props.files_of.clone());
    linux_apps_section(props, shared, &profiles, &linux);
    windows_apps_section(shared, profiles, &windows, windows_ready);
}

fn default_programs_section(shared: &Shared) {
    SectionTitle("Default Programs".into());
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        for (name, tag, media) in [
            ("Web addresses", "default:web", MediaType::WebLink),
            ("Mail addresses", "default:mail", MediaType::MailLink),
        ] {
            let found = crate::links::resolve(media);
            let detail = if found.candidates.is_empty() {
                "No program for them is installed."
            } else {
                ""
            };
            let sh = Rc::clone(&sh);
            rows.row(name, detail, move || {
                if !found.candidates.is_empty() {
                    let mut choices = Vec::with_capacity(found.candidates.len());
                    for c in &found.candidates {
                        let change = ConfigChange::SetIntent {
                            media,
                            verb: found.verb,
                            target: c.target.clone(),
                        };
                        choices.push(choice(
                            c.label.clone(),
                            c.target == found.default,
                            act(&sh, UiAction::UpdateConfig(change)),
                        ));
                    }
                    PopUp(&sh, tag, name, choices);
                }
            });
        }
    });
}

fn open_files_section(shared: &Shared) {
    let files = crate::vfs_ro::open_files();
    if files.is_empty() {
        return;
    }
    SectionTitle("Open Files".into());
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        for file in &files {
            let program = crate::live_window::trusted_label(file.guest, 0);
            let right = if file.change {
                "can change this file"
            } else {
                "can only read this file"
            };
            let sh = Rc::clone(&sh);
            let mut detail =
                String::with_capacity(program.len() + right.len() + file.path.len() + 3);
            append_open_file_detail_into(&mut detail, &program, right, &file.path);
            let (guest, grant, change) = (file.guest, file.grant, file.change);
            rows.row(file.name.clone(), detail, move || {
                if change {
                    let stop = UiAction::StopFileChanges { guest, grant };
                    let mut tag_buf = [0u8; 64];
                    let tag = format_file_stop_tag_stack(guest.instance, grant, &mut tag_buf);
                    button(&sh, tag, "Make Read-Only", ButtonKind::Normal, stop);
                }
            });
        }
    });
}
