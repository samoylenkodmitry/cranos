use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_shell::controls::{Badge, ButtonKind};
use cranos_shell::theme::palette;

use crate::svm_uefi::windows_base::State;
use crate::system_config::ConfigChange;
use crate::ui::UiAction;
use crate::ui_kit::{PopUp, Shared, act, choice};

use super::super::shell::{Rows, button};

pub(super) fn windows_vm_rows(rows: &Rows, shared: &Shared, ready: bool) {
    let state = crate::svm_uefi::windows_base::state();
    let running = crate::svm_uefi::is_agent_mode_enabled() && !crate::svm_uefi::is_preparing();
    let detail = match &state {
        _ if running => "Running".into(),
        _ if !ready => "The OVMF firmware or the managed win11.img is missing.".into(),
        State::Ready => "Programs open from the stored Windows.".into(),
        State::Prepares => "CranOS prepares Windows.".into(),
        State::Failed(why) => cranos_runtime::user_message::app_launch_failure("Windows", why),
        State::Nothing => String::new(),
    };
    let sh = Rc::clone(shared);
    rows.row("Windows 11", detail, move || {
        if !running {
            Badge(
                if ready { "Ready" } else { "Not installed" }.into(),
                if ready {
                    palette().green
                } else {
                    palette().orange
                },
            );
            return;
        }
        let open = crate::win_agent_host::recovery_desktop_active();
        let label = if open {
            "Return to App Windows"
        } else {
            "Open Recovery Desktop"
        };
        button(
            &sh,
            "windows:recovery",
            label,
            ButtonKind::Normal,
            UiAction::SetWinRecoveryDesktop(!open),
        );
    });
    if ready {
        windows_processors_row(rows, shared);
        rows.note(cranos_runtime::windows_container::PROCESSORS);
        rows.note(cranos_runtime::windows_container::CHANGES);
        rows.note(if crate::lock_screen::has_password() {
            "The prepared Windows lies on the disk and is encrypted. The password of CranOS opens it. Your files are not encrypted."
        } else if crate::store_key::can_save(crate::store_key::Kind::Systems) {
            "The prepared Windows lies on the disk and is encrypted. This computer holds the key, so a person with this \
             computer can open it. Your files and the saved memory of other programs are not encrypted."
        } else {
            "CranOS has no key from this computer, so the prepared Windows does not go to the disk. CranOS prepares it again after \
             the next start of the computer."
        });
    }
    if let Some((container, usage)) = crate::svm_uefi::active_temp_disk_usage()
        && usage.cap_pages > 0
    {
        let kind = if container.shared {
            "Shared temporary disk"
        } else {
            "Own temporary disk"
        };
        let low = usage.is_low_space();
        rows.row(
            join3(kind, " of ", &container.container_name),
            usage.format_apps_usage(),
            move || {
                if low {
                    Badge("Almost full".into(), palette().orange);
                }
            },
        );
    }
}

fn windows_processors_row(rows: &Rows, shared: &Shared) {
    use crate::svm_uefi::processors::{Setting, setting};
    let Setting {
        wanted,
        next,
        stored,
        too_few,
    } = setting();
    let detail = match too_few {
        Some(_) if wanted == 2 => {
            "This computer has too few cores for two processors, so Windows has one."
        }
        Some(_) => {
            "This computer has too few cores for more than one processor, so Windows has one."
        }
        None if stored.is_some_and(|count| count != next) => {
            "CranOS prepares Windows again while no Windows program is open. Until then programs open with the earlier number."
        }
        None => "",
    };
    let sh = Rc::clone(shared);
    rows.row("Processors of Windows", detail, move || {
        let set = |count| {
            act(
                &sh,
                UiAction::UpdateConfig(ConfigChange::SetWindowsProcessors(count)),
            )
        };
        let choices = [("One", 1), ("Two", 2), ("Three", 3), ("Four", 4)]
            .map(|(name, count)| choice(name, wanted == usize::from(count), set(count)));
        PopUp(
            &sh,
            "windows:processors",
            "Processors of Windows",
            choices.into(),
        );
    });
}
