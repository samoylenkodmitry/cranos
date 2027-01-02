use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::ui_frame_hotpath::write_prefixed_u64_into;
use cranos_shell::controls::{ButtonKind, Group, PushButton, SectionTitle};

use crate::ui::UiAction;
use crate::ui_kit::{Shared, edit};

use super::super::super::shell::Rows;

pub(in crate::system_ui::storage) fn kept_card_rows(shared: &Shared) {
    let programs = crate::kept_cards::list();
    if programs.is_empty() {
        return;
    }
    let programs = Rc::new(programs);
    SectionTitle("Graphics Card".into());
    let sh = Rc::clone(shared);
    Group(move || {
        let rows = Rows::default();
        for (index, (name, _)) in programs.iter().enumerate() {
            let (sh, list_row) = (Rc::clone(&sh), Rc::clone(&programs));
            rows.row(
                name.clone(),
                "Closed. It keeps its pictures on the graphics card, so it opens at once.",
                move || {
                    let mut tag = String::with_capacity(16);
                    write_prefixed_u64_into(&mut tag, "card:end:", index as u64);
                    let list_btn = Rc::clone(&list_row);
                    let end = edit(&sh, move |s| {
                        if let Some((_, program)) = list_btn.get(index) {
                            s.actions.push(UiAction::EndKeptCard(program.clone()));
                        }
                    });
                    PushButton(tag, "End".into(), ButtonKind::Normal, true, end);
                },
            );
        }
    });
}
