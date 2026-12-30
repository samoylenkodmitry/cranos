use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::write_quoted_field_error_into;
use cranos_runtime::intent::{IntentResolution, IntentTarget, NativeHandler};
use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::menu::MenuItem;

use crate::ui::{UiAction, UiHandle};

use super::wiring::command;

pub(in crate::files_ui) fn open_with(
    shared: &UiHandle,
    path: &str,
    found: &IntentResolution,
    has_model: bool,
) -> Vec<MenuItem> {
    let mut items = Vec::with_capacity(found.candidates.len() * 2 + 5);
    items.push(MenuItem::Title(String::from("Open With")));
    let mut tag = String::with_capacity(24);
    for (index, app) in found.candidates.iter().enumerate() {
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
    for (index, app) in found.candidates.iter().enumerate() {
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
