use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::idle::IdleConfig;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::append_after_minutes_into;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join3;
use cranos_shell::controls::{Badge, ButtonKind, Group, Note, PushButton};
use cranos_shell::theme::{palette, space};
use cranpose::prelude::*;

use crate::system_config::ConfigChange;
use crate::system_ui::shell::{Rows, SystemTab, button, title};
use crate::ui::UiAction;
use crate::ui_kit::{PopUp, Shared, act, choice, edit};

pub(in crate::system_ui) fn lock_page(shared: &Shared) {
    use crate::lock_screen::{Task, has_password};
    title(SystemTab::LockScreen, || {});
    let (locks, sh) = (has_password(), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let detail = if locks {
            "CranOS asks for it at each start and after each lock."
        } else {
            "Without a password every person at this computer can use the desktop."
        };
        let sh2 = Rc::clone(&sh);
        rows.row("Password", detail, move || {
            if locks {
                button(
                    &sh2,
                    "lock:change",
                    "Change…",
                    ButtonKind::Normal,
                    UiAction::Password(Task::Change),
                );
                Spacer(Modifier::empty().width(space::S));
                button(
                    &sh2,
                    "lock:remove",
                    "Remove…",
                    ButtonKind::Normal,
                    UiAction::Password(Task::Remove),
                );
            } else {
                button(
                    &sh2,
                    "lock:set",
                    "Set Password…",
                    ButtonKind::Primary,
                    UiAction::Password(Task::Set),
                );
            }
        });
        if let Some((state, detail)) = crate::vm_snapshot_store::close::progress() {
            rows.row("Memory from before the password", detail, move || {
                Badge(state.into(), palette().label_secondary)
            });
        }
        old_memory_row(&rows, &sh);
        if locks {
            let sh2 = Rc::clone(&sh);
            let keys =
                crate::shell_ui::shortcut(&cranos_runtime::hotkeys::HotkeyAction::LockScreen);
            rows.row("Lock the screen", keys, move || {
                button(
                    &sh2,
                    "lock:now",
                    "Lock Now",
                    ButtonKind::Normal,
                    UiAction::LockScreen,
                );
            });
        }
    });
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        let idle = crate::system_config::idle();
        let set = |idle| UiAction::UpdateConfig(ConfigChange::SetIdle(idle));
        let sh2 = Rc::clone(&sh);
        rows.row("Turn the display off", "Sound and a full screen program keep it on. CranOS does not see a film without sound in a window.", move || {
            let mut choices = Vec::with_capacity(IdleConfig::MINUTES.len());
            for display_minutes in IdleConfig::MINUTES {
                let name = display_minutes.map_or_else(
                    || String::from("Never"),
                    |minutes| {
                        let mut s = String::with_capacity(20);
                        append_after_minutes_into(&mut s, u64::from(minutes));
                        s
                    },
                );
                choices.push(choice(name, idle.display_minutes == display_minutes, act(&sh2, set(IdleConfig { display_minutes, ..idle }))));
            }
            PopUp(&sh2, "idle:display", "Turn the display off", choices);
        });
        if locks && idle.display_minutes.is_some() {
            let next = act(
                &sh,
                set(IdleConfig {
                    lock: !idle.lock,
                    ..idle
                }),
            );
            rows.switch_static(
                "idle:lock",
                "Lock when the display turns off",
                "",
                idle.lock,
                next,
            );
        }
    });
    let ink = palette().label_secondary;
    for line in [
        "The lock screen takes keys only from this computer, not from the network. Open programs continue behind it.",
        "With a password CranOS encrypts the memory of the programs that you close and the prepared Windows. Your \
         files and the names of your programs are not encrypted. A person can start another system on this computer \
         and read them. A program with access to the raw disk can remove the password while the desktop is open.",
        "After you set a password, CranOS also encrypts the memory that it saved before. Then it overwrites the old \
         places. It does this while no program starts, and it can take some minutes. A drive can keep old data in \
         places that CranOS cannot reach. If you remove the password, a person with the disk can open the saved \
         memory.",
        "If you forget the password, start another system and remove the file EFI/cranos/LOCK.KEY from the EFI \
         partition. CranOS then asks for the old password before it opens the memory that it saved with it. You can \
         also delete this memory. The programs then start new, and their files stay.",
    ] {
        Note(line.into(), ink);
    }
}

fn old_memory_row(rows: &Rows, shared: &Shared) {
    use cranos_runtime::old_memory::{Answer, Question, names};
    let Some(programs) = crate::old_memory::programs().filter(|programs| !programs.is_empty())
    else {
        return;
    };
    let (names_text, sh) = (names(programs.iter()), Rc::clone(shared));
    let question = Rc::new(Question::about_all(programs));
    let detail = join3(&names_text, ". ", &question.text());
    rows.row("Memory that CranOS cannot open", detail, move || {
        if question.has_password() {
            let q_pw = Rc::clone(&question);
            let pw_act = edit(&sh, move |s| {
                s.actions.push(UiAction::OldMemory {
                    question: (*q_pw).clone(),
                    answer: Answer::TypePassword,
                });
            });
            PushButton(
                "lock:old".into(),
                "Type Old Password…".into(),
                ButtonKind::Normal,
                true,
                pw_act,
            );
            Spacer(Modifier::empty().width(space::S));
        }
        let q_del = Rc::clone(&question);
        let del_act = edit(&sh, move |s| {
            s.actions.push(UiAction::OldMemory {
                question: (*q_del).clone(),
                answer: Answer::Delete,
            });
        });
        PushButton(
            "lock:delete".into(),
            question.delete_button().into(),
            ButtonKind::Normal,
            true,
            del_act,
        );
    });
}
