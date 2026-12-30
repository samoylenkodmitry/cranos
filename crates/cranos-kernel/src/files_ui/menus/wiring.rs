use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::compose_shell_files_hotpath::write_item_count_command_into;
use cranos_shell::controls::Action;
use cranos_shell::menu::{Command, MenuItem};

use crate::ui::{UiAction, UiHandle, UiShared};
use crate::ui_kit;

pub(in crate::files_ui) fn edit(
    shared: &UiHandle,
    change: impl Fn(&mut UiShared) + 'static,
) -> Action {
    Action::new(ui_kit::edit(&shared.0, change))
}

pub(in crate::files_ui) fn act(shared: &UiHandle, action: UiAction) -> Action {
    Action::new(ui_kit::act(&shared.0, action))
}

pub(in crate::files_ui) fn open_menu(
    shared: &UiHandle,
    items: impl Fn(&UiHandle) -> Vec<MenuItem> + 'static,
) -> Action {
    let shared = shared.clone();
    Action::new(move || ui_kit::open_menu(&shared.0, items(&shared)))
}

pub(super) fn command(
    shared: &UiHandle,
    tag: &str,
    label: impl Into<String>,
    change: impl Fn(&mut UiShared) + 'static,
) -> Command {
    let run = edit(shared, move |s| {
        s.desktop.close_popovers();
        change(s);
    });
    Command::new(label, move || run.run()).tag(tag)
}

pub(super) fn with_count(command: &str, count: usize) -> String {
    let mut out = String::with_capacity(command.len() + 16);
    write_item_count_command_into(command, count, "", &mut out);
    out
}

pub(super) fn with_reason(mut items: Vec<MenuItem>, why: Option<String>) -> Vec<MenuItem> {
    if let Some(why) = why {
        items.push(MenuItem::Separator);
        items.push(MenuItem::Note(why));
    }
    items
}
