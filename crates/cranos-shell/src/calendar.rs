//! Calendar of the menu bar: the date, the time zone and one month.

use std::rc::Rc;

use cranos_runtime::time_zone::{DateTime, Month};
use cranpose::prelude::*;

use crate::controls::{ButtonKind, IconButton, Label, PushButton};
use crate::icons::Symbol;
use crate::theme::{metric, palette, radius, size, space, strong, text};

const CELL_W: f32 = 34.0;
const CELL_H: f32 = 26.0;
const WEEKS: u8 = 6;
const LINE_H: f32 = 18.0;
/// Size of the calendar with its padding. Each month has the same size, so the arrows stay in
/// their place.
pub const WIDTH: f32 = 7.0 * CELL_W + 2.0 * space::M;
pub const HEIGHT: f32 =
    2.0 * space::M + 2.0 * LINE_H + 2.0 * metric::CONTROL_H + (WEEKS as f32 + 1.0) * CELL_H + 4.0 * space::S;

#[composable]
fn Cell(value: String, ink: Color, fill: Color, bold: bool, tag: &'static str) {
    let place = Modifier::empty().size_points(CELL_W, CELL_H);
    Box(place, BoxSpec::default().content_alignment(Alignment::CENTER), move || {
        let mark = Modifier::empty().size_points(CELL_H, CELL_H).background(fill).rounded_corners(radius::PILL);
        let mark = if tag.is_empty() { mark } else { mark.test_tag(tag) };
        let value = value.clone();
        Box(mark, BoxSpec::default().content_alignment(Alignment::CENTER), move || {
            let style = if bold { strong(ink, size::BODY) } else { text(ink, size::BODY) };
            Text(value.clone(), Modifier::empty(), style);
        });
    });
}

/// One month. `now` marks the present day. `zone` names the time zone.
#[composable]
pub fn Calendar(
    now: DateTime,
    zone: String,
    page: Month,
    on_page: impl Fn(Month) + 'static,
    on_settings: impl Fn() + 'static,
) {
    let on_page: Rc<dyn Fn(Month)> = Rc::new(on_page);
    let on_settings = Rc::new(on_settings);
    Column(
        Modifier::empty().fill_max_size().padding(space::M),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            let p = palette();
            let zone = zone.clone();
            Column(Modifier::empty().fill_max_width(), ColumnSpec::default(), move || {
                let line = || Modifier::empty().fill_max_width().height(LINE_H);
                Label(now.long_date(), strong(p.label, size::BODY), line());
                Label(zone.clone(), text(p.label_secondary, size::CAPTION), line());
            });
            let on_page = Rc::clone(&on_page);
            Row(
                Modifier::empty().fill_max_width().height(metric::CONTROL_H),
                RowSpec::default().vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Label(page.title(), strong(p.label, size::BODY), Modifier::empty().weight(1.0));
                    for (tag, name, symbol, to) in [
                        ("calendar:previous", "Previous Month", Symbol::Left, page.previous()),
                        ("calendar:next", "Next Month", Symbol::Right, page.next()),
                    ] {
                        let on_page = Rc::clone(&on_page);
                        IconButton(tag.into(), name.into(), symbol, false, true, move || on_page(to));
                    }
                },
            );
            Column(Modifier::empty().fill_max_width(), ColumnSpec::default(), move || {
                Row(Modifier::empty(), RowSpec::default(), move || {
                    for day in ["Mo", "Tu", "We", "Th", "Fr", "Sa", "Su"] {
                        Cell(day.into(), p.label_tertiary, Color::TRANSPARENT, false, "");
                    }
                });
                for week in 0..WEEKS {
                    Row(Modifier::empty().height(CELL_H), RowSpec::default(), move || {
                        for place in week * 7..week * 7 + 7 {
                            let day = (place + 1).checked_sub(page.lead()).filter(|day| (1..=page.days()).contains(day));
                            let today = page == now.month() && day == Some(now.day);
                            let (ink, fill) = match today {
                                true => (p.on_accent, p.accent),
                                false => (p.label, Color::TRANSPARENT),
                            };
                            let value = day.map_or_else(String::new, |day| day.to_string());
                            Cell(value, ink, fill, today, if today { "calendar:today" } else { "" });
                        }
                    });
                }
            });
            let on_settings = Rc::clone(&on_settings);
            PushButton(
                "calendar:settings".into(),
                "Date and Time Settings…".into(),
                ButtonKind::Normal,
                true,
                move || on_settings(),
            );
        },
    );
}
