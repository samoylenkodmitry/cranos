use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::installer::BuilderPresence;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{format_paren_count, join2};
use cranos_runtime::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;
use cranos_runtime::user_message::{InstallFailure, NetFailure, install_notice};
use cranos_shell::controls::{
    Badge, ButtonKind, Details, Group, Note, PushButton, SectionTitle, TextField,
};
use cranos_shell::icons::{AppIcon, AppIconView, Symbol};
use cranos_shell::theme::{palette, size, space, strong, text};
use cranpose::prelude::*;

use crate::app_installer::{InstallerSnapshot, PackageSource};
use crate::desktop::InputTarget;
use crate::ui::UiAction;
use crate::ui_kit::{NetworkHelp, PopUp, Shared, act, choice, edit, type_into};

use super::shell::{Rows, SystemTab, SystemViewProps, button, hint, is_narrow, title};

pub(super) fn installer_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    title(SystemTab::Installer, || {});
    let (p_q, sh) = (Rc::clone(props), Rc::clone(shared));
    let focused = props.cursor_in(InputTarget::InstallerQuery);
    let searching = props.installer.searching;
    Row(
        Modifier::empty().fill_max_width(),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let focus = type_into(&sh, InputTarget::InstallerQuery);
            let field = Modifier::empty().weight(1.0);
            TextField(
                "installer:query".into(),
                Some(Symbol::Search),
                String::from(&*p_q.installer_query),
                "Search Arch packages and the AUR".into(),
                focused,
                field,
                focus,
            );
            let label = if searching { "Searching" } else { "Search" };
            PushButton(
                "installer:search".into(),
                label.into(),
                ButtonKind::Primary,
                !searching,
                act(&sh, UiAction::InstallerSearch),
            );
        },
    );
    let sh = Rc::clone(shared);
    Row(
        Modifier::empty()
            .fill_max_width()
            .padding_symmetric(0.0, space::XS),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            hint("Examples");
            let names = ["keepassxc", "firefox", "vlc", "gimp", "obsidian"];
            for name in names.into_iter().take(if is_narrow() { 3 } else { 5 }) {
                let search = edit(&sh, move |s| {
                    assign_str_reusing_capacity(&mut s.installer_query, name);
                    s.actions.push(UiAction::InstallerSearch);
                });
                PushButton(
                    join2("installer:example:", name),
                    name.into(),
                    ButtonKind::Normal,
                    true,
                    search,
                );
            }
        },
    );
    let state = &props.installer;
    if state.builder_notice.is_some() {
        let (st_not, sh) = (Rc::clone(state), Rc::clone(shared));
        Group(move || {
            let Some(notice) = &st_not.builder_notice else {
                return;
            };
            let (looks, sh) = (
                st_not.builder_caps.presence == BuilderPresence::Unknown,
                Rc::clone(&sh),
            );
            let help = if looks {
                ""
            } else {
                "Copy the file to a disk of this computer. Then press Check Again."
            };
            Rows::default().row(notice.as_str(), help, move || {
                button(
                    &sh,
                    "installer:rescan",
                    "Check Again",
                    ButtonKind::Normal,
                    UiAction::InstallerRescan,
                );
            });
            if !looks {
                let st_det = Rc::clone(&st_not);
                Details("installer:details".into(), move || {
                    Note(st_det.builder_caps.file_note(), palette().label_secondary)
                });
            }
        });
    }
    if state.active_install.is_some() {
        let (st_act, sh) = (Rc::clone(state), Rc::clone(shared));
        Group(move || {
            let Some(active) = &st_act.active_install else {
                return;
            };
            let rows = Rows::default();
            let cancel_label = match active.stage {
                cranos_runtime::installer::InstallStage::Publishing => "Finishing",
                cranos_runtime::installer::InstallStage::Cancelling => "Cancelling",
                _ => "Cancel",
            };
            let job_id = active.job_id;
            let can_cancel = active.can_cancel;
            let sh2 = Rc::clone(&sh);
            rows.row("Installing", &active.description, move || {
                PushButton(
                    "installer:cancel".into(),
                    cancel_label.into(),
                    ButtonKind::Normal,
                    can_cancel,
                    act(&sh2, UiAction::InstallerCancel(job_id)),
                );
            });
        });
    } else if !state.status.is_empty() {
        Note(install_notice(&state.status), palette().label);
        // The person can do something about it, so the reason is one click away.
        if state.status.contains("without the GPU") {
            Details("installer:cause".into(), || {
                Note(NO_DRIVER.into(), palette().label_secondary)
            });
        }
    }
    // The page shows two kinds of errors in one place. Those of a search name the list of packages.
    let (search, install) = match &state.error {
        Some(error) if error.starts_with("Arch API") || error.starts_with("AUR API") => {
            (Some(error), None)
        }
        other => (None, other.as_ref()),
    };
    if let Some(error) = install {
        let (failure, st_err) = (InstallFailure::new(error), Rc::clone(state));
        Group(move || {
            Rows::default().row(failure.text, failure.help, || {});
            let st_det = Rc::clone(&st_err);
            Details("installer:cause".into(), move || {
                if let Some(cause) = &st_det.error {
                    Note(cause.clone(), palette().label_secondary);
                }
            });
        });
    }
    if let Some(error) = search {
        let (failure, sh) = (NetFailure::new(error), Rc::clone(shared));
        let text = if state.results.is_empty() {
            failure.text
        } else {
            "One of the two package lists did not answer. Some packages are missing here."
        };
        Group(move || {
            Rows::default().row(text, "", || {});
            NetworkHelp(&sh, "installer:search", &failure);
        });
    }
    if let Some(name) = &state.selected_pkg {
        package_details(name, state, shared);
    }
    if state.results.is_empty() {
        return;
    }
    let first = state.query.is_empty();
    SectionTitle(if first {
        "Suggestions".into()
    } else {
        format_paren_count("Results", state.results.len(), "")
    });
    let (state, sh) = (Rc::clone(state), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        for (idx, hit) in state.results.iter().take(24).enumerate() {
            let selected = state.selected_pkg.as_deref() == Some(hit.name.as_str());
            rows.next();
            PackageRow(Rc::clone(&state), idx, selected, Rc::clone(&sh));
        }
    });
}

const NO_DRIVER: &str = "The file pkgbuilder.img has no driver for the graphics card.";

#[composable(no_skip)]
fn PackageRow(state: Rc<InstallerSnapshot>, idx: usize, selected: bool, shared: Shared) {
    Row(
        Modifier::empty()
            .fill_max_width()
            .padding_symmetric(0.0, space::S),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::M))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let Some(hit) = state.results.get(idx) else {
                return;
            };
            let p = palette();
            let aur = hit.source == PackageSource::Aur;
            AppIconView(AppIcon::Letter(hit.name.clone()), 36.0, String::new());
            let st_col = Rc::clone(&state);
            Column(
                Modifier::empty().weight(1.0),
                ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(2.0)),
                move || {
                    let st_row = Rc::clone(&st_col);
                    Row(
                        Modifier::empty(),
                        RowSpec::default()
                            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                            .vertical_alignment(VerticalAlignment::CenterVertically),
                        move || {
                            if let Some(hit) = st_row.results.get(idx) {
                                Text(
                                    hit.name.clone(),
                                    Modifier::empty(),
                                    strong(p.label, size::BODY),
                                );
                                Text(
                                    hit.version.clone(),
                                    Modifier::empty(),
                                    text(p.label_secondary, size::CAPTION),
                                );
                                Badge(
                                    if aur { "AUR" } else { "Arch" }.into(),
                                    if aur { p.orange } else { p.blue },
                                );
                            }
                        },
                    );
                    if let Some(hit) = st_col.results.get(idx)
                        && !hit.description.is_empty()
                    {
                        Text(
                            hit.description.clone(),
                            Modifier::empty(),
                            text(p.label_secondary, size::CAPTION),
                        );
                    }
                },
            );
            let st_sel = Rc::clone(&state);
            let select = edit(&shared, move |s| {
                if let Some(hit) = st_sel.results.get(idx) {
                    s.actions
                        .push(UiAction::InstallerSelect(hit.name.clone(), hit.source));
                }
            });
            let label = if selected { "Selected" } else { "Get" };
            PushButton(
                join2("installer:get:", &hit.name),
                label.into(),
                ButtonKind::Normal,
                !selected,
                select,
            );
        },
    );
}

fn package_details(name: &str, state: &Rc<InstallerSnapshot>, shared: &Shared) {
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
                    "Logins and documents stay after the app closes.",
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
        if (state.persistent_home || joined.is_none())
            && let Some(notice) = &state.home_notice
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
