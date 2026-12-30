use alloc::rc::Rc;
use alloc::vec::Vec;

use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_shell::controls::{ButtonKind, Group, PushButton, SectionTitle};

use crate::app_installer::InstallerSnapshot;
use crate::ui::UiAction;
use crate::ui_kit::{PopUp, Shared, act, choice, edit};

use super::super::shell::Rows;

pub(super) fn package_details(name: &str, state: &Rc<InstallerSnapshot>, shared: &Shared) {
    SectionTitle(join2("Install ", name));
    let (state, sh) = (Rc::clone(state), Rc::clone(shared));
    Group(move || {
        // The installer can only add to an image that it built.
        let mut profiles = crate::app_registry::snapshot().0;
        profiles.retain(|p| cranos_runtime::linux_app::is_package_image(&p.image));
        let joined_idx = state
            .target_container
            .as_ref()
            .and_then(|id| profiles.iter().position(|p| p.id == *id));
        let profiles = Rc::new(profiles);
        let rows = Rows::default();
        let (sh2, st_row, profiles_row) = (Rc::clone(&sh), Rc::clone(&state), Rc::clone(&profiles));
        rows.row("Container", "", move || {
            let now = st_row.target_container.as_deref();
            let mut choices = Vec::with_capacity(1 + profiles_row.len());
            choices.push(choice(
                "New container",
                now.is_none(),
                act(&sh2, UiAction::InstallerSetTargetContainer(None)),
            ));
            for (p_idx, profile) in profiles_row.iter().enumerate() {
                let on = now == Some(profile.id.as_str());
                let profs_p = Rc::clone(&profiles_row);
                choices.push(choice(
                    profile.label.as_str(),
                    on,
                    edit(&sh2, move |s| {
                        if let Some(p) = profs_p.get(p_idx) {
                            s.actions
                                .push(UiAction::InstallerSetTargetContainer(Some(p.id.clone())));
                        }
                    }),
                ));
            }
            PopUp(&sh2, "installer:target", "Container", choices);
        });
        let joined = joined_idx.and_then(|i| profiles.get(i));
        if let Some(target) = joined {
            rows.note(crate::app_installer::target_note(target, &profiles));
        } else {
            let options = [
                ("web", "installer:option:web", "Network", "", state.web),
                (
                    "gpu",
                    "installer:option:gpu",
                    "Graphics card",
                    "",
                    state.gpu,
                ),
                ("audio", "installer:option:audio", "Sound", "", state.audio),
                (
                    "home",
                    "installer:option:home",
                    "Saved home",
                    "Logins and documents stay after the app closes. Saved on ext4 when available.",
                    state.persistent_home,
                ),
                (
                    "clipboard",
                    "installer:option:clipboard",
                    "Read the clipboard without a question",
                    "",
                    state.auto_clipboard,
                ),
            ];
            for (key, tag, name, detail, on) in options {
                rows.switch_static(
                    tag,
                    name,
                    detail,
                    on,
                    act(&sh, UiAction::InstallerToggleOption(key)),
                );
            }
        }
        if let Some(notice) = &state.home_notice
            && state.install_block_reason.as_deref() != Some(notice.as_str())
        {
            rows.note(notice.as_str());
        }
        if let Some(reason) = &state.install_block_reason {
            rows.note(reason.as_str());
        }
        let (sh2, busy, joins, blocked) = (
            Rc::clone(&sh),
            state.installing.is_some(),
            joined.is_some(),
            state.install_block_reason.is_some(),
        );
        if let Some(target) = joined.filter(|_| state.asks_target && !busy) {
            let package = state.selected_pkg.as_deref().unwrap_or_default();
            rows.note(crate::app_installer::target_question(package, target));
            let into = join2("Install Into ", &target.label);
            rows.row("", "", move || {
                let install = act(&sh2, UiAction::InstallerInstall { confirmed: true });
                PushButton(
                    "installer:into".into(),
                    into.clone(),
                    ButtonKind::Normal,
                    !blocked,
                    install,
                );
                let new = act(&sh2, UiAction::InstallerSetTargetContainer(None));
                PushButton(
                    "installer:new".into(),
                    "Use a New Container".into(),
                    ButtonKind::Primary,
                    true,
                    new,
                );
            });
            return;
        }
        rows.row("", "", move || {
            let label = match (busy, joins) {
                (true, _) => "Installing",
                (false, true) => "Install Into Container",
                (false, false) => "Install",
            };
            PushButton(
                "installer:install".into(),
                label.into(),
                ButtonKind::Primary,
                !busy && !blocked,
                act(&sh2, UiAction::InstallerInstall { confirmed: false }),
            );
        });
    });
}
