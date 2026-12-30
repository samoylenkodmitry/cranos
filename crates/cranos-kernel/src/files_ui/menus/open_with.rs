use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::write_quoted_field_error_into;
use cranos_runtime::intent::{IntentResolution, IntentTarget, NativeHandler};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::menu::{Command, MenuItem};

use crate::ui::{UiAction, UiHandle};

use super::wiring::{command, open_menu};

/// The programs that fit the file. The last line opens a menu with the other programs.
pub(in crate::files_ui) fn open_with(
    shared: &UiHandle,
    path: &str,
    found: &IntentResolution,
    has_model: bool,
) -> Vec<MenuItem> {
    let mut items = programs(shared, path, found, has_model, true);
    if found.candidates.iter().any(|app| !app.fits) {
        let (path, found) = (String::from(path), Rc::new(found.clone()));
        let others = open_menu(shared, move |shared| {
            programs(shared, &path, &found, has_model, false)
        });
        items.push(MenuItem::Separator);
        items.push(
            Command::new("Other Programs…", move || others.run())
                .tag("files:others")
                .into(),
        );
    }
    let (media, verb) = (found.media, found.verb);
    if found.is_user_override {
        items.push(MenuItem::Separator);
        items.push(
            command(shared, "files:default", "Use the Standard App", move |s| {
                s.actions.push(UiAction::FilesClearDefault { media, verb });
            })
            .into(),
        );
    }
    items
}

fn programs(
    shared: &UiHandle,
    path: &str,
    found: &IntentResolution,
    has_model: bool,
    fits: bool,
) -> Vec<MenuItem> {
    let apps = || {
        let all = found.candidates.iter().enumerate();
        all.filter(move |(_, app)| app.fits == fits)
    };
    let mut items = Vec::with_capacity(apps().count() * 2 + 7);
    items.push(MenuItem::Title(String::from("Open With")));
    let mut tag = String::with_capacity(24);
    for (index, app) in apps() {
        let action = UiAction::FilesOpenWith {
            path: String::from(path),
            target: app.target.clone(),
        };
        let usable = has_model || app.target != IntentTarget::Native(NativeHandler::AiChat);
        write_prefixed_u64_into(&mut tag, "files:with:", index as u64);
        items.push(
            command(shared, &tag, app.label.clone(), move |s| {
                s.actions.push(action.clone())
            })
            .enabled(usable)
            .into(),
        );
    }
    items.push(MenuItem::Separator);
    let mut always_title = String::with_capacity(28 + found.media.category().len());
    write_quoted_field_error_into(
        "Always Open ",
        found.media.category(),
        " Files With",
        &mut always_title,
    );
    items.push(MenuItem::Title(always_title));
    let (media, verb) = (found.media, found.verb);
    for (index, app) in apps() {
        let action = UiAction::FilesSetDefault {
            media,
            verb,
            target: app.target.clone(),
        };
        write_prefixed_u64_into(&mut tag, "files:always:", index as u64);
        items.push(
            command(shared, &tag, app.label.clone(), move |s| {
                s.actions.push(action.clone())
            })
            .checked(app.is_default)
            .into(),
        );
    }
    items
}
