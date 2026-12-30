use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;

use cranos_shell::controls::{ButtonKind, Group, PushButton, SectionTitle};

use crate::ui::UiAction;
use crate::ui_kit::{Shared, edit};

use super::super::shell::{Rows, button};

/// The files that each program can read again after its next start. `shown` is the program whose files
/// the person looks at.
pub(super) fn earlier_files_section(shared: &Shared, shown: Option<Rc<str>>) {
    let programs = crate::opened_files::list();
    if programs.is_empty() {
        return;
    }
    SectionTitle("Files of Earlier Sessions".into());
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        for program in &programs {
            let open = shown.as_deref() == Some(&*program.key);
            let count = program.files.len();
            let files = if count == 1 {
                String::from("1 file")
            } else {
                format!("{count} files")
            };
            let detail = format!("The program can read {files} again after its next start.");
            let (view, key) = (Rc::clone(&sh), program.key.clone());
            rows.row(program.label.clone(), detail, move || {
                let next = (!open).then(|| key.clone());
                let label = if open { "Hide" } else { "Show" };
                let show = edit(&view, move |s| s.files_of.clone_from(&next));
                PushButton(
                    format!("files:show:{key}"),
                    label.into(),
                    ButtonKind::Normal,
                    true,
                    show,
                );
            });
            for file in program.files.iter().filter(|_| open) {
                let name = file.path.rsplit('/').next().unwrap_or(&file.path);
                let forget = UiAction::ForgetFile {
                    program: program.key.clone(),
                    number: file.number,
                };
                let (view, tag) = (Rc::clone(&sh), format!("file:forget:{}", file.number));
                // The disk of the file can be missing now, or it has another name than before.
                let vol = crate::storage_bridge::service_vol_with(&file.volume);
                let place =
                    vol.map_or_else(|| file.path.clone(), |vol| format!("/{vol}{}", file.path));
                rows.row(String::from(name), place, move || {
                    button(&view, &tag, "Forget", ButtonKind::Normal, forget.clone());
                });
            }
        }
    });
}
