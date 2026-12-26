//! Question before a program without network sends an address to a program with network.

use std::rc::Rc;

use cranpose::prelude::*;

use crate::controls::{Action, ButtonKind, Label, PushButton};
use crate::icons::{Symbol, SymbolView};
use crate::theme::{code, palette, radius, size, space, text};

pub const WIDTH: f32 = 460.0;
pub const HEIGHT: f32 = 316.0;
const ICON: f32 = 32.0;
const PLACE: f32 = 18.0;
// The width of a letter of the code face is 0.6 of its size.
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

/// Formats the trailing-host summary of `place` into `out` with zero extra allocations.
pub fn short_place_into(place: &str, out: &mut String) {
    out.clear();
    if place.len() <= PLACE_COLUMNS {
        out.push_str(place);
        return;
    }
    if PLACE_COLUMNS == 0 {
        return;
    }
    if place.is_ascii() {
        out.push('\u{2026}');
        if PLACE_COLUMNS > 1 {
            out.push_str(&place[place.len() - (PLACE_COLUMNS - 1)..]);
        }
        return;
    }
    if PLACE_COLUMNS == 1 {
        out.push('\u{2026}');
        return;
    }
    let mut rev = place.char_indices().rev();
    let Some((start, _)) = rev.nth(PLACE_COLUMNS - 2) else {
        out.push_str(place);
        return;
    };
    let fits_all = match rev.next() {
        None => true,
        Some(_) => rev.next().is_none(),
    };
    if fits_all {
        out.push_str(place);
        return;
    }
    out.push('\u{2026}');
    out.push_str(&place[start..]);
}

// The end of a host decides who owns it. A long host loses its start here. The full address below
// has all of it. The code face makes the width of the text certain, so the label never cuts the end.
#[cfg(test)]
fn short_place(place: &str) -> String {
    let mut out = String::with_capacity(PLACE_COLUMNS * 4);
    short_place_into(place, &mut out);
    out
}

/// Wraps `address` at `COLUMNS` characters into `out`, reusing `out`'s buffer.
pub fn wrap_address_into(address: &str, out: &mut String) {
    out.clear();
    if address.is_empty() || COLUMNS == 0 {
        out.push_str(address);
        return;
    }
    let needed = address.len() + address.len() / COLUMNS + 1;
    out.reserve(needed);
    if address.is_ascii() {
        let mut offset = 0usize;
        while offset < address.len() {
            if offset > 0 {
                out.push('\n');
            }
            let end = (offset + COLUMNS).min(address.len());
            out.push_str(&address[offset..end]);
            offset = end;
        }
        return;
    }
    for (at, letter) in address.chars().enumerate() {
        if at > 0 && at % COLUMNS == 0 {
            out.push('\n');
        }
        out.push(letter);
    }
}

/// Formats the cross-program link prompt explanation into `out`, reusing `out`'s buffer.
pub fn link_notice_into(sender: &str, program: &str, out: &mut String) {
    out.clear();
    out.reserve(sender.len() * 2 + program.len() + 92);
    out.push_str(sender);
    out.push_str(" sends it to ");
    out.push_str(program);
    out.push_str(". ");
    out.push_str(sender);
    out.push_str(" has no network. The address can carry data from it to this place.");
}

// Cuts the address into lines. A person must be able to see each part of it.
#[cfg(test)]
fn lines(address: &str) -> String {
    let mut out = String::with_capacity(address.len() + address.len() / COLUMNS + 1);
    wrap_address_into(address, &mut out);
    out
}

/// Content of the panel with the question. The panel is `WIDTH` by `HEIGHT`.
#[composable]
pub fn LinkQuestion(ask: LinkText, answers: LinkAnswers) {
    let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let ask = Rc::new(ask);
    let answers = Rc::new(answers);
    Column(
        Modifier::empty().fill_max_size().padding(space::L),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            let p = palette();
            let row_ask = Rc::clone(&ask);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .vertical_alignment(VerticalAlignment::CenterVertically)
                    .horizontal_arrangement(LinearArrangement::spaced_by(space::M)),
                move || {
                    SymbolView(Symbol::Globe, ICON, p.accent);
                    let place_ask = Rc::clone(&row_ask);
                    Column(Modifier::empty().weight(1.0), ColumnSpec::default(), move || {
                        let mut place = String::with_capacity(PLACE_COLUMNS * 2);
                        short_place_into(&place_ask.place, &mut place);
                        Label("Open this address?".into(), text(p.label_secondary, size::CAPTION), Modifier::empty());
                        Label(place, code(p.label, PLACE), Modifier::empty().test_tag("link:place"));
                    });
                },
            );
            let mut notice = String::new();
            link_notice_into(&ask.sender, &ask.program, &mut notice);
            Text(notice, Modifier::empty(), text(p.label, size::BODY));
            let addr_ask = Rc::clone(&ask);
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
                    let mut address = String::new();
                    wrap_address_into(&addr_ask.address, &mut address);
                    Text(address, Modifier::empty().test_tag("link:address"), code(p.label, size::CAPTION));
                },
            );
            let answers = Rc::clone(&answers);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                move || {
                    let ready = answers.ready;
                    let (cancel, open, allow) = (answers.cancel.clone(), answers.open.clone(), answers.allow.clone());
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
#[path = "tests/link_tests.rs"]
mod tests;
