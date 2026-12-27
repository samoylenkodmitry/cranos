//! Text of an editor. Each line has a number and its own color.

use std::cell::{Cell, RefCell};
use std::ops::Range;
use std::rc::Rc;

use cranos_runtime::text_edit::TextEdit;
use cranpose::prelude::*;
use cranpose_ui::text::{AnnotatedString, TextLayoutOptions, prepare_text_layout};

use crate::controls::{CachedText, CursorTextAnnotated, CursorTextCache};
use crate::files::push_u64;
use crate::text_mouse::{OnEdit, Spot, TextMouse, reveal};
use crate::theme::{code, palette, size, space};

const NUMBER_W: f32 = 34.0;
const LINE_PAD: f32 = 2.0;
// Height of a line that no layout measured yet.
const LINE_H: f32 = 20.0;

const SMALL_LINE_NUMBERS: [&str; 128] = [
    "1", "2", "3", "4", "5", "6", "7", "8", "9", "10", "11", "12", "13", "14", "15", "16", "17",
    "18", "19", "20", "21", "22", "23", "24", "25", "26", "27", "28", "29", "30", "31", "32", "33",
    "34", "35", "36", "37", "38", "39", "40", "41", "42", "43", "44", "45", "46", "47", "48", "49",
    "50", "51", "52", "53", "54", "55", "56", "57", "58", "59", "60", "61", "62", "63", "64", "65",
    "66", "67", "68", "69", "70", "71", "72", "73", "74", "75", "76", "77", "78", "79", "80", "81",
    "82", "83", "84", "85", "86", "87", "88", "89", "90", "91", "92", "93", "94", "95", "96", "97",
    "98", "99", "100", "101", "102", "103", "104", "105", "106", "107", "108", "109", "110", "111",
    "112", "113", "114", "115", "116", "117", "118", "119", "120", "121", "122", "123", "124",
    "125", "126", "127", "128",
];

// Sizes of the lines after the last layout.
type Sizes = Rc<RefCell<Vec<Rc<Cell<Size>>>>>;
type SpotFn = Rc<dyn Fn(Point) -> Spot>;

struct LineCache {
    source: Rc<str>,
    lines: Rc<Vec<Range<usize>>>,
    room: Rc<Cell<f32>>,
    spot: SpotFn,
}

// Number, top and height of the first line that `wanted` takes, or of the last line.
fn find_line(sizes: &Sizes, wanted: impl Fn(usize, f32) -> bool) -> (usize, f32, f32) {
    let sizes = sizes.borrow();
    let mut place = (0, 0.0, LINE_H);
    let mut bottom = 0.0;
    for (index, size) in sizes.iter().enumerate() {
        let height = Some(size.get().height)
            .filter(|&height| height > 0.0)
            .unwrap_or(LINE_H);
        place = (index, bottom, height);
        bottom += height;
        if wanted(index, bottom) {
            break;
        }
    }
    place
}

/// Fills `out` with byte ranges for each line of `source` without line endings, reusing capacity.
pub fn line_ranges_into(source: &str, out: &mut Vec<Range<usize>>) {
    out.clear();
    if out.capacity() == 0 {
        let line_count = source.as_bytes().iter().filter(|&&b| b == b'\n').count() + 1;
        out.reserve(line_count.max(8));
    }
    let mut start = 0;
    for line in source.split('\n') {
        let end = start + line.len();
        out.push(start..end);
        start = end + 1;
    }
}

/// Appends `<tag>:<one_based_line>` directly into `out` without clearing existing content.
pub fn append_line_tag_into(tag: &str, one_based_line: usize, out: &mut String) {
    out.reserve(tag.len() + 1 + 20);
    out.push_str(tag);
    out.push(':');
    push_u64(out, one_based_line as u64);
}

/// Formats `<tag>:<one_based_line>` into `out` reusing `out`'s buffer.
pub fn line_tag_into(tag: &str, one_based_line: usize, out: &mut String) {
    out.clear();
    append_line_tag_into(tag, one_based_line, out);
}

/// Appends a 1-based line number string directly into `out` without clearing existing content.
pub fn append_line_number_into(one_based_line: usize, out: &mut String) {
    if let Some(&s) = one_based_line
        .checked_sub(1)
        .and_then(|i| SMALL_LINE_NUMBERS.get(i))
    {
        out.push_str(s);
        return;
    }
    push_u64(out, one_based_line as u64);
}

/// Formats a 1-based line number string into `out` reusing `out`'s buffer.
pub fn line_number_into(one_based_line: usize, out: &mut String) {
    out.clear();
    append_line_number_into(one_based_line, out);
}

// Bytes of each line without its line end.
#[cfg(test)]
fn line_ranges(source: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    line_ranges_into(source, &mut out);
    out
}

/// The scrolled text. `edit` comes with the keyboard, and the page then follows the cursor. `ink` gives the
/// color of a line. `tag` and the number of a line name the line.
#[composable(no_skip)]
#[allow(clippy::too_many_arguments)]
pub fn TextPage(
    tag: String,
    source: String,
    edit: Option<TextEdit>,
    caret: bool,
    ink: Rc<dyn Fn(&str) -> Color>,
    scroll: ScrollState,
    modifier: Modifier,
    on_edit: OnEdit,
) {
    let mouse = remember(|| Rc::new(TextMouse::default())).with(Rc::clone);
    let sizes = remember(Sizes::default).with(Rc::clone);
    let seen = remember(|| Rc::new(Cell::new(Seen::default()))).with(Rc::clone);
    let line_cache = remember(|| RefCell::new(Option::<LineCache>::None));
    let tag_cache = remember(|| RefCell::new(Rc::<str>::from("")));
    let tag_rc: Rc<str> = tag_cache.with(|cell| {
        let mut slot = cell.borrow_mut();
        if &**slot != tag.as_str() {
            *slot = Rc::from(tag.as_str());
        }
        Rc::clone(&slot)
    });
    BoxWithConstraints(modifier.background(palette().content), move |place| {
        let edit = edit.map(|edit| edit.within(&source));
        let room = place.max_width().0 - 2.0 * space::M - NUMBER_W;
        let (source_rc, lines, spot) = line_cache.with(|cell| {
            let mut slot = cell.borrow_mut();
            let rebuild = slot
                .as_ref()
                .is_none_or(|c| &*c.source != source.as_str() || c.lines.is_empty());
            if rebuild {
                let source_rc: Rc<str> = Rc::from(source.as_str());
                let line_est = source.as_bytes().iter().filter(|&&b| b == b'\n').count() + 1;
                let mut ranges = Vec::with_capacity(line_est.max(8));
                line_ranges_into(&source, &mut ranges);
                let lines = Rc::new(ranges);
                let room_cell = Rc::new(Cell::new(room));
                let spot: SpotFn = {
                    let (text_rc, found, measured, room_ref) = (
                        Rc::clone(&source_rc),
                        Rc::clone(&lines),
                        Rc::clone(&sizes),
                        Rc::clone(&room_cell),
                    );
                    Rc::new(move |at| {
                        let (index, top, _) = find_line(&measured, |_, bottom| at.y < bottom);
                        let line = &text_rc[found[index].clone()];
                        let at = Point {
                            x: at.x - space::M - NUMBER_W,
                            y: at.y - top - LINE_PAD,
                        };
                        let style = code(Color::WHITE, size::BODY);
                        let layout = prepare_text_layout(
                            &AnnotatedString::from(line),
                            &style,
                            TextLayoutOptions::default(),
                            Some(room_ref.get()),
                        );
                        Spot::in_layout(line, &layout, at).after(found[index].start)
                    })
                };
                *slot = Some(LineCache {
                    source: source_rc,
                    lines,
                    room: room_cell,
                    spot,
                });
            }
            let cached = slot.as_ref().expect("line_cache populated");
            cached.room.set(room);
            (
                Rc::clone(&cached.source),
                Rc::clone(&cached.lines),
                Rc::clone(&cached.spot),
            )
        });
        sizes.borrow_mut().resize_with(lines.len(), Rc::default);
        if mouse.has_put(edit, seen.get().edit) {
            seen.set(Seen { edit, tries: 0 });
        } else {
            follow(&lines, &sizes, scroll, place.max_height().0, &seen, edit);
        }
        mouse.show_shared(Rc::clone(&source_rc), edit, spot, on_edit.clone());
        let (source_rc, mouse, sizes) =
            (Rc::clone(&source_rc), Rc::clone(&mouse), Rc::clone(&sizes));
        let (tag_rc, ink, on_edit) = (Rc::clone(&tag_rc), Rc::clone(&ink), on_edit.clone());
        Column(
            Modifier::empty()
                .fill_max_size()
                .vertical_scroll(scroll, false)
                .padding_symmetric(0.0, space::S),
            ColumnSpec::default(),
            move || {
                let (source_rc, lines, sizes) =
                    (Rc::clone(&source_rc), Rc::clone(&lines), Rc::clone(&sizes));
                let (tag_rc, ink, on_edit, taken) = (
                    Rc::clone(&tag_rc),
                    Rc::clone(&ink),
                    on_edit.clone(),
                    Rc::clone(&mouse),
                );
                Column(
                    Modifier::empty().fill_max_width().then(mouse.modifier()),
                    ColumnSpec::default(),
                    move || {
                        for (index, range) in lines.iter().enumerate() {
                            let line = &source_rc[range.clone()];
                            let size = Rc::clone(&sizes.borrow()[index]);
                            let (mouse, on_edit) = (Rc::clone(&taken), on_edit.clone());
                            let end = TextEdit::at(&source_rc, range.end);
                            CodeLine(
                                Rc::clone(&tag_rc),
                                index,
                                range.start,
                                range.end,
                                Rc::clone(&source_rc),
                                edit,
                                caret,
                                ink(line),
                                size,
                                move || {
                                    // The keyboard pressed this line. The mouse put the cursor already.
                                    if !mouse.end_press() {
                                        on_edit.run(Some(end));
                                    }
                                },
                            );
                        }
                    },
                );
            },
        );
    });
}

// The cursor that the page showed last, and the frames that tried to show the present one.
#[derive(Clone, Copy, Default)]
struct Seen {
    edit: Option<TextEdit>,
    tries: u8,
}

// Scrolls to the cursor after it moved. The page stays where the person scrolled it until the next move.
fn follow(
    lines: &[Range<usize>],
    sizes: &Sizes,
    scroll: ScrollState,
    height: f32,
    seen: &Cell<Seen>,
    edit: Option<TextEdit>,
) {
    let Seen {
        edit: before,
        tries,
    } = seen.replace(Seen { edit, tries: 0 });
    let (Some(edit), Some(_)) = (edit.filter(|_| before != edit), before) else {
        return;
    };
    let line = lines
        .partition_point(|line| line.end < edit.cursor())
        .min(lines.len().saturating_sub(1));
    let (_, top, line_height) = find_line(sizes, |index, _| index == line);
    // The padding of the page belongs to the first line and to the last one.
    let bottom = top + line_height + 2.0 * space::S;
    let now = scroll.value_non_reactive();
    let target = reveal(now, height, top, bottom);
    if target != now {
        scroll.scroll_to(target);
    }
    // A new line at the end makes the page longer in the next layout. The next frame then scrolls again.
    if (scroll.value_non_reactive() - target).abs() >= 1.0 && tries < 2 {
        seen.set(Seen {
            edit: before,
            tries: tries + 1,
        });
    }
}

struct LineTagCache {
    prefix: Rc<str>,
    index: usize,
    buf: String,
}

struct LineNumberCache {
    index: usize,
    buf: String,
    text: CachedText,
}

// One line: its number, its first byte in the text and its characters.
#[composable]
#[allow(clippy::too_many_arguments)]
fn CodeLine(
    tag_prefix: Rc<str>,
    index: usize,
    start: usize,
    end: usize,
    source: Rc<str>,
    edit: Option<TextEdit>,
    caret: bool,
    ink: Color,
    measured: Rc<Cell<Size>>,
    on_key: impl Fn() + 'static,
) {
    let p = palette();
    let tag_cache = remember(|| {
        RefCell::new(LineTagCache {
            prefix: Rc::from(""),
            index: usize::MAX,
            buf: String::with_capacity(24),
        })
    });
    let tag_mod = tag_cache.with(|cell| {
        let mut slot = cell.borrow_mut();
        if slot.index != index
            || (!Rc::ptr_eq(&slot.prefix, &tag_prefix) && *slot.prefix != *tag_prefix)
        {
            slot.prefix = Rc::clone(&tag_prefix);
            slot.index = index;
            line_tag_into(&tag_prefix, index + 1, &mut slot.buf);
        }
        Modifier::empty()
            .fill_max_width()
            .report_size(measured)
            .test_tag(slot.buf.as_str())
    });
    let cursor = edit
        .map(|edit| edit.cursor())
        .filter(|at| (start..=end).contains(at));
    let here = cursor.is_some();
    let selected = edit.map_or(0..0, |edit| edit.selection());
    let sel_start = selected.start.clamp(start, end) - start;
    let sel_end = selected.end.clamp(start, end) - start;
    let cursor = cursor.filter(|_| caret).map(|at| at - start);
    Button(
        tag_mod
            .background(if here { p.group } else { Color::TRANSPARENT })
            .padding_symmetric(space::M, LINE_PAD),
        ButtonSpec::default(),
        on_key,
        move || {
            let source = Rc::clone(&source);
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default(),
                move || {
                    let number = if here { p.label } else { p.label_tertiary };
                    if let Some(&static_num) = SMALL_LINE_NUMBERS.get(index) {
                        Text(
                            static_num,
                            Modifier::empty().width(NUMBER_W),
                            code(number, size::CAPTION),
                        );
                    } else {
                        let num_cache = remember(|| {
                            RefCell::new(LineNumberCache {
                                index: usize::MAX,
                                buf: String::with_capacity(16),
                                text: CachedText::new(),
                            })
                        });
                        let num_text = num_cache.with(|cell| {
                            let LineNumberCache {
                                index: cached_index,
                                buf,
                                text,
                            } = &mut *cell.borrow_mut();
                            if *cached_index != index {
                                *cached_index = index;
                                line_number_into(index + 1, buf);
                                text.update_str(buf)
                            } else {
                                text.clone_shared()
                            }
                        });
                        Text(
                            num_text,
                            Modifier::empty().width(NUMBER_W),
                            code(number, size::CAPTION),
                        );
                    }
                    let line = &source[start..end];
                    let line_cache = remember(|| RefCell::new(CursorTextCache::new()));
                    let text_slice = if line.is_empty() { " " } else { line };
                    if line.is_empty() && cursor.is_none() && sel_start == sel_end {
                        BasicText(
                            " ",
                            Modifier::empty(),
                            code(ink, size::BODY),
                            TextOverflow::Clip,
                            true,
                            usize::MAX,
                            1,
                        );
                    } else {
                        let shown = line_cache.with(|cell| {
                            cell.borrow_mut()
                                .update(text_slice, sel_start..sel_end, p.accent)
                        });
                        if cursor.is_some() {
                            CursorTextAnnotated(
                                shown,
                                cursor,
                                false,
                                Modifier::empty(),
                                code(ink, size::BODY),
                            );
                        } else {
                            BasicText(
                                shown,
                                Modifier::empty(),
                                code(ink, size::BODY),
                                TextOverflow::Clip,
                                true,
                                usize::MAX,
                                1,
                            );
                        }
                    }
                },
            );
        },
    );
}

#[cfg(test)]
#[path = "tests/text_page_tests.rs"]
mod tests;
