use cranos_runtime::kernel_desktop_reg_wififw_hotpath::write_app_open_tag_into;
use cranos_runtime::kernel_ui_registry_launcher_hotpath::StackOrSpillList;
use cranos_runtime::saved_apps::SLOTS;
use cranos_shell::controls::ToggleButton;
use cranpose::prelude::*;

use crate::interactive::storage::{apps, has_any};

fn launcher_items() -> StackOrSpillList<(u64, String, bool), SLOTS> {
    let mut out = StackOrSpillList::new();
    if !has_any() {
        return out;
    }
    let list = apps();
    for app in list.iter() {
        let status = app.life.status();
        out.push((status.handle, app.name.clone(), status.surface.is_some()));
    }
    out
}

#[composable(no_skip)]
pub fn Launcher(revision: u64) {
    let _ = revision;
    let mut items = launcher_items();
    if items.is_empty() {
        return;
    }
    items.drain_each(|(handle, name, active)| {
        let mut tag = String::with_capacity(28);
        write_app_open_tag_into(&mut tag, handle);
        ToggleButton(tag, name, active, move || {
            let _ = crate::applications::open(handle);
        });
    });
}
