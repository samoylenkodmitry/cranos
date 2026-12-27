//! Question before a program without network sends an address to a program with network.

use std::cell::RefCell;
use std::rc::Rc;

use cranpose::prelude::*;

use crate::controls::{
    Action, ButtonKind, CachedText, LabelAnnotated, PushButtonStr, assign_str_reusing_capacity,
};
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

/// Appends the trailing-host summary of `place` directly into `out` without clearing existing content.
pub fn append_short_place_into(place: &str, out: &mut String) {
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

/// Formats the trailing-host summary of `place` into `out` with zero extra allocations.
pub fn short_place_into(place: &str, out: &mut String) {
    out.clear();
    append_short_place_into(place, out);
}

// The end of a host decides who owns it. A long host loses its start here. The full address below
// has all of it. The code face makes the width of the text certain, so the label never cuts the end.
#[cfg(test)]
fn short_place(place: &str) -> String {
    let mut out = String::with_capacity(PLACE_COLUMNS * 4);
    short_place_into(place, &mut out);
    out
}

/// Appends `address` wrapped at `COLUMNS` characters directly into `out` without clearing existing content.
pub fn append_wrap_address_into(address: &str, out: &mut String) {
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

/// Wraps `address` at `COLUMNS` characters into `out`, reusing `out`'s buffer.
pub fn wrap_address_into(address: &str, out: &mut String) {
    out.clear();
    append_wrap_address_into(address, out);
}

/// Appends the cross-program link prompt explanation directly into `out` without clearing existing content.
pub fn append_link_notice_into(sender: &str, program: &str, out: &mut String) {
    out.reserve(sender.len() * 2 + program.len() + 92);
    out.push_str(sender);
    out.push_str(" sends it to ");
    out.push_str(program);
    out.push_str(". ");
    out.push_str(sender);
    out.push_str(" has no network. The address can carry data from it to this place.");
}

/// Formats the cross-program link prompt explanation into `out`, reusing `out`'s buffer.
pub fn link_notice_into(sender: &str, program: &str, out: &mut String) {
    out.clear();
    append_link_notice_into(sender, program, out);
}

// Cuts the address into lines. A person must be able to see each part of it.
#[cfg(test)]
fn lines(address: &str) -> String {
    let mut out = String::with_capacity(address.len() + address.len() / COLUMNS + 1);
    wrap_address_into(address, &mut out);
    out
}

#[derive(Default)]
struct LinkQuestionCache {
    ask: Option<LinkText>,
    scratch: String,
    place: CachedText,
    notice: CachedText,
    address: CachedText,
}

/// Content of the panel with the question. The panel is `WIDTH` by `HEIGHT`.
#[composable]
pub fn LinkQuestion(ask: LinkText, answers: LinkAnswers) {
    let scroll = remember(|| ScrollState::new(0.0)).with(|s| *s);
    let cache = remember(|| RefCell::new(LinkQuestionCache::default()));
    let (place_text, notice_text, address_text) = cache.with(|cell| {
        let c = &mut *cell.borrow_mut();
        if c.ask.as_ref() != Some(&ask) {
            short_place_into(&ask.place, &mut c.scratch);
            let _ = c.place.update_str(&c.scratch);
            link_notice_into(&ask.sender, &ask.program, &mut c.scratch);
            let _ = c.notice.update_str(&c.scratch);
            wrap_address_into(&ask.address, &mut c.scratch);
            let _ = c.address.update_str(&c.scratch);
            match c.ask.as_mut() {
                Some(prev) => {
                    assign_str_reusing_capacity(&mut prev.sender, &ask.sender);
                    assign_str_reusing_capacity(&mut prev.program, &ask.program);
                    assign_str_reusing_capacity(&mut prev.place, &ask.place);
                    assign_str_reusing_capacity(&mut prev.address, &ask.address);
                }
                None => c.ask = Some(ask),
            }
        }
        (
            c.place.clone_shared(),
            c.notice.clone_shared(),
            c.address.clone_shared(),
        )
    });
    let answers = Rc::new(answers);
    Column(
        Modifier::empty().fill_max_size().padding(space::L),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            let p = palette();
            let place_text = place_text.clone();
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .vertical_alignment(VerticalAlignment::CenterVertically)
                    .horizontal_arrangement(LinearArrangement::spaced_by(space::M)),
                move || {
                    SymbolView(Symbol::Globe, ICON, p.accent);
                    let place_text = place_text.clone();
                    Column(
                        Modifier::empty().weight(1.0),
                        ColumnSpec::default(),
                        move || {
                            BasicText(
                                "Open this address?",
                                Modifier::empty(),
                                text(p.label_secondary, size::CAPTION),
                                TextOverflow::Ellipsis,
                                false,
                                1,
                                1,
                            );
                            LabelAnnotated(
                                place_text.clone(),
                                code(p.label, PLACE),
                                Modifier::empty().test_tag("link:place"),
                            );
                        },
                    );
                },
            );
            Text(
                notice_text.clone(),
                Modifier::empty(),
                text(p.label, size::BODY),
            );
            let address_text = address_text.clone();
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
                    Text(
                        address_text.clone(),
                        Modifier::empty().test_tag("link:address"),
                        code(p.label, size::CAPTION),
                    );
                },
            );
            let answers = Rc::clone(&answers);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                move || {
                    let ready = answers.ready;
                    let (cancel, open, allow) = (
                        answers.cancel.clone(),
                        answers.open.clone(),
                        answers.allow.clone(),
                    );
                    PushButtonStr(
                        "link:cancel",
                        "Cancel",
                        ButtonKind::Normal,
                        true,
                        move || cancel.run(),
                    );
                    Box(Modifier::empty().weight(1.0), BoxSpec::default(), || {});
                    PushButtonStr(
                        "link:allow",
                        "Allow for This Session",
                        ButtonKind::Normal,
                        ready,
                        move || allow.run(),
                    );
                    PushButtonStr("link:open", "Open", ButtonKind::Primary, ready, move || {
                        open.run()
                    });
                },
            );
        },
    );
}

#[cfg(test)]
#[path = "tests/link_tests.rs"]
mod tests;
