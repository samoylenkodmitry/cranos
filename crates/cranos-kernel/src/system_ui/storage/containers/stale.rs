use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::append_container_stale_detail_into;
use cranos_runtime::linux_app::Entry;
use cranos_runtime::system_config::{BootApp, SystemConfig, container_key_eq};
use cranos_shell::controls::{ButtonKind, PushButton};

use crate::system_config::ConfigChange;
use crate::ui::UiAction;
use crate::ui_kit::{Shared, edit};

use super::super::super::shell::Rows;

pub(super) fn stale_container_rows(
    rows: &Rows,
    sh: &Shared,
    cfg: &SystemConfig,
    catalog: &[Entry],
) {
    // Settings of containers that the catalog no longer has.
    let known = |key: &str| catalog.iter().any(|e| container_key_eq(e, key));
    for pref in cfg.containers.iter().filter(|p| !known(&p.key)) {
        let key: Rc<str> = Rc::from(pref.key.as_str());
        let mut detail = String::with_capacity(48);
        append_container_stale_detail_into(&mut detail, pref.persistence.as_str());
        stale_row(rows, sh, &pref.key, detail, move || {
            ConfigChange::ClearContainerPersistence {
                key: String::from(&*key),
            }
        });
    }
    for key_str in cfg.muted.iter().filter(|key| !known(key)) {
        let key: Rc<str> = Rc::from(key_str.as_str());
        stale_row(
            rows,
            sh,
            key_str,
            "Messages turned off without a container",
            move || ConfigChange::SetMuted {
                key: String::from(&*key),
                muted: false,
            },
        );
    }
    for app in &cfg.boot_apps {
        if let BootApp::Container(key_str) = app
            && !known(key_str)
        {
            let key: Rc<str> = Rc::from(key_str.as_str());
            stale_row(
                rows,
                sh,
                key_str,
                "Startup entry without a container",
                move || ConfigChange::SetBootOnStart {
                    app: BootApp::Container(String::from(&*key)),
                    enabled: false,
                },
            );
        }
    }
}

fn stale_row(
    rows: &Rows,
    shared: &Shared,
    key: &str,
    detail: impl Into<String>,
    make_clear: impl Fn() -> ConfigChange + 'static,
) {
    let sh = Rc::clone(shared);
    let make_clear = Rc::new(make_clear);
    rows.row(key, detail, move || {
        let mk = Rc::clone(&make_clear);
        let clear = edit(&sh, move |s| {
            s.actions.push(UiAction::UpdateConfig(mk()));
        });
        PushButton(
            String::new(),
            "Clear".into(),
            ButtonKind::Normal,
            true,
            clear,
        );
    });
}
