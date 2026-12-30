use super::super::app::apps;
use super::actions::Action;
use super::panel::files_for;
use cranos_runtime::kernel_session_docs_hotpath::{
    format_native_doc_choice_into, format_native_doc_target_into, format_native_doc_title_into,
};
use cranos_runtime::kernel_wifi_pci_naga_tls_hotpath::SmallItemList;
use std::rc::Rc;

pub(super) struct DialogBody {
    pub(super) message: String,
    pub(super) choice: String,
    pub(super) buttons: [(&'static str, Action); 3],
    pub(super) button_count: usize,
    pub(super) targets: SmallItemList<(String, Action), 4>,
}

pub(super) struct Dialog {
    pub(super) revision: u64,
    pub(super) title: String,
    pub(super) body: Rc<DialogBody>,
}

pub(super) fn dialog() -> Option<Dialog> {
    let list = apps();
    let owner = list.iter().find(|a| a.panel.is_some())?;
    let p = owner.panel.as_ref()?;
    let files = files_for(owner)?;
    let mut buttons = [("", Action::Close); 3];
    let mut button_count = 0usize;
    let mut targets = SmallItemList::new();
    if p.job.is_none() {
        if p.names.len() > 1 {
            buttons[button_count] = ("Next file", Action::Next);
            button_count += 1;
        }
        if files.has_backup() {
            buttons[button_count] = (
                if p.backup {
                    "Show current"
                } else {
                    "Show backup"
                },
                Action::Switch,
            );
            button_count += 1;
            if p.key().is_some() {
                buttons[button_count] =
                    (if p.backup { "Restore" } else { "Back up" }, Action::Copy);
                button_count += 1;
            }
        }
    }
    for other in list.iter().filter(|a| a.file != owner.file) {
        let Some(run) = other.life.status().run else {
            continue;
        };
        let Some(process) = other.process.as_ref() else {
            continue;
        };
        if process.services.files.is_err() {
            continue;
        }
        if let Some(grant) = process
            .services
            .selected
            .as_ref()
            .filter(|s| s.from_owner(&files.current))
        {
            let mut label = String::with_capacity(28 + grant.key().len() + other.file.len());
            format_native_doc_target_into(Some(grant.key()), &other.file, &mut label);
            targets.push((label, Action::Revoke(run)));
        } else if p.job.is_none() && !p.backup && p.key().is_some() {
            let mut label = String::with_capacity(20 + other.file.len());
            format_native_doc_target_into(None, &other.file, &mut label);
            targets.push((label, Action::Share(run)));
        }
    }
    let mut title = String::with_capacity(24 + owner.file.len());
    format_native_doc_title_into(p.backup, &owner.file, &mut title);
    let mut choice = String::new();
    if let Some(k) = p.key() {
        choice.reserve(32 + k.len());
        format_native_doc_choice_into(p.index + 1, p.names.len(), k, &mut choice);
    }
    Some(Dialog {
        revision: p.revision,
        title,
        body: Rc::new(DialogBody {
            message: p.message.clone(),
            choice,
            buttons,
            button_count,
            targets,
        }),
    })
}
