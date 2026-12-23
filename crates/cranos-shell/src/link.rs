//! Question before a program without network sends an address to a program with network.

use cranpose::prelude::*;

use crate::controls::{Action, ButtonKind, Label, PushButton};
use crate::icons::{Symbol, SymbolView};
use crate::theme::{code, palette, radius, size, space, text};

pub const WIDTH: f32 = 460.0;
pub const HEIGHT: f32 = 316.0;
const ICON: f32 = 32.0;
const PLACE: f32 = 18.0;
/// The width of a letter of the code face is 0.6 of its size.
const COLUMNS: usize = ((WIDTH - 2.0 * space::L - 2.0 * space::S) / (0.6 * size::CAPTION)) as usize;
const PLACE_COLUMNS: usize = ((WIDTH - 2.0 * space::L - ICON - space::M) / (0.6 * PLACE)) as usize;

/// What the person needs for the answer. All names come from the desktop and not from the sender.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkText {
    /// The program that sends the address.
    pub sender: String,
    /// The program that opens the address.
    pub program: String,
    /// The host of a page or the receiver of a mail.
    pub place: String,
    /// The whole address. It has ASCII letters only.
    pub address: String,
}

#[derive(Clone, PartialEq)]
pub struct LinkAnswers {
    /// `open` and `allow` take a click. `cancel` always does.
    pub ready: bool,
    pub cancel: Action,
    pub open: Action,
    /// Opens the address and asks no more for this pair of programs in this session.
    pub allow: Action,
}

/// The end of a host decides who owns it. A long host loses its start here. The full address below
/// has all of it. The code face makes the width of the text certain, so the label never cuts the end.
fn short_place(place: &str) -> String {
    let letters = place.chars().count();
    if letters <= PLACE_COLUMNS {
        return place.into();
    }
    core::iter::once('\u{2026}').chain(place.chars().skip(letters + 1 - PLACE_COLUMNS)).collect()
}

/// Cuts the address into lines. A person must be able to see each part of it.
fn lines(address: &str) -> String {
    let mut out = String::with_capacity(address.len() + address.len() / COLUMNS + 1);
    for (at, letter) in address.chars().enumerate() {
        if at > 0 && at % COLUMNS == 0 {
            out.push('\n');
        }
        out.push(letter);
    }
    out
}

/// Content of the panel with the question. The panel is `WIDTH` by `HEIGHT`.
#[composable]
pub fn LinkQuestion(ask: LinkText, answers: LinkAnswers) {
    let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
    Column(
        Modifier::empty().fill_max_size().padding(space::L),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            let p = palette();
            let LinkText { sender, program, place, address } = ask.clone();
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .vertical_alignment(VerticalAlignment::CenterVertically)
                    .horizontal_arrangement(LinearArrangement::spaced_by(space::M)),
                {
                    let place = short_place(&place);
                    move || {
                        SymbolView(Symbol::Globe, ICON, p.accent);
                        let place = place.clone();
                        Column(Modifier::empty().weight(1.0), ColumnSpec::default(), move || {
                            Label("Open this address?".into(), text(p.label_secondary, size::CAPTION), Modifier::empty());
                            Label(place.clone(), code(p.label, PLACE), Modifier::empty().test_tag("link:place"));
                        });
                    }
                },
            );
            Text(
                format!(
                    "{sender} sends it to {program}. {sender} has no network. The address can carry data from it to this place."
                ),
                Modifier::empty(),
                text(p.label, size::BODY),
            );
            let address = lines(&address);
            Column(
                Modifier::empty()
                    .fill_max_width()
                    .weight(1.0)
                    .background(p.control)
                    .rounded_corners(radius::CONTROL)
                    .vertical_scroll(scroll, false)
                    .padding(space::S),
                ColumnSpec::default(),
                move || {
                    Text(address.clone(), Modifier::empty().test_tag("link:address"), code(p.label, size::CAPTION));
                },
            );
            let answers = answers.clone();
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                move || {
                    let LinkAnswers { ready, cancel, open, allow } = answers.clone();
                    PushButton("link:cancel".into(), "Cancel".into(), ButtonKind::Normal, true, move || cancel.run());
                    Box(Modifier::empty().weight(1.0), BoxSpec::default(), || {});
                    PushButton("link:allow".into(), "Allow for This Session".into(), ButtonKind::Normal, ready, move || allow.run());
                    PushButton("link:open".into(), "Open".into(), ButtonKind::Primary, ready, move || open.run());
                },
            );
        },
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_person_sees_every_letter_and_the_real_owner() {
        let address = format!("https://example.org/{}", "abc".repeat(700));
        assert_eq!(lines(&address).replace('\n', ""), address);
        assert!(lines(&address).lines().all(|line| line.len() <= COLUMNS));
        assert_eq!(short_place("example.org"), "example.org");
        let long = format!("bank.example.{}.evil.example", "a".repeat(60));
        assert!(short_place(&long).ends_with(".evil.example"));
        assert!(!short_place(&long).contains("bank"));
        assert_eq!(short_place(&long).chars().count(), PLACE_COLUMNS);
    }
}
