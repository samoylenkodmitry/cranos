use alloc::rc::Rc;

use cranos_runtime::installer::BuilderPresence;
use cranos_runtime::user_message::{InstallFailure, NetFailure, install_notice};
use cranos_shell::controls::{ButtonKind, Details, Group, Note, PushButton};
use cranos_shell::theme::palette;

use crate::ui::UiAction;
use crate::ui_kit::{NetworkHelp, Shared, act};

use super::super::shell::{Rows, SystemTab, SystemViewProps, button, title};
use super::details::package_details;
use super::results::results_section;
use super::search::search_header;

const NO_DRIVER: &str = "The file pkgbuilder.img has no driver for the graphics card.";

pub(in crate::system_ui) fn installer_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    title(SystemTab::Installer, || {});
    search_header(props, shared);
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
    results_section(state, shared);
}
