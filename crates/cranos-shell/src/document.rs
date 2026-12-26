//! Markdown document with code cards. The chat, the library and the web reader show their text
//! with it. The editor takes the color of its lines from here.

use std::cell::RefCell;
use std::rc::Rc;

use cranpose::prelude::*;
use cranpose::text::AnnotatedString;

use crate::controls::{ButtonKind, PushButton, Separator};
use crate::theme::{code, palette, radius, size, space, strong, text};

const MAX_BLOCKS: usize = 120;
const MAX_CODE_LINES: usize = 64;

#[derive(Clone, Debug, PartialEq, Eq)]
enum Block {
    Heading {
        level: u8,
        text: String,
    },
    Code {
        lang: String,
        code: String,
    },
    Bullet {
        marker: String,
        lead: Option<String>,
        body: String,
    },
    Quote(String),
    Table {
        headers: Vec<String>,
        rows: Vec<Vec<String>>,
    },
    Rule,
    Paragraph(String),
}

fn is_rule_line(s: &str) -> bool {
    if s.len() < 3 {
        return false;
    }
    let b = s.as_bytes();
    let ch = b[0];
    (ch == b'-' || ch == b'*' || ch == b'_') && b.iter().all(|&c| c == ch || c == b' ')
}

fn is_table_sep(s: &str) -> bool {
    s.contains('|')
        && s.bytes()
            .all(|c| matches!(c, b'|' | b'-' | b':' | b' ' | b'\t'))
        && s.contains('-')
}

fn split_table_cells(line: &str) -> Vec<String> {
    let trimmed = line.trim().trim_matches('|');
    trimmed
        .split('|')
        .map(|cell| strip_inline_md(cell.trim()))
        .collect()
}

fn parse_numbered_prefix(line: &str) -> Option<(String, &str)> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() && i < 3 && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i > 0 && i + 1 < bytes.len() && (bytes[i] == b'.' || bytes[i] == b')') && bytes[i + 1] == b' '
    {
        let mut marker = String::with_capacity(i + 1);
        marker.push_str(&line[..i]);
        marker.push('.');
        return Some((marker, line[i + 2..].trim_start()));
    }
    None
}

fn push_stripped_link_label(label: &str, out: &mut String) {
    let mut copy_from = 0;
    for (idx, b) in label.bytes().enumerate() {
        if b == b'*' || b == b'`' {
            out.push_str(&label[copy_from..idx]);
            copy_from = idx + 1;
        }
    }
    out.push_str(&label[copy_from..]);
}

/// Strips inline Markdown delimiters (`**`, `__`, `*`, `` ` ``, `[label](url)`) into `out`.
pub fn strip_inline_md_into(raw: &str, out: &mut String) {
    out.clear();
    let bytes = raw.as_bytes();
    if !bytes.iter().any(|&b| matches!(b, b'[' | b'*' | b'_' | b'`')) {
        out.push_str(raw);
        return;
    }
    let n = bytes.len();
    let mut i = 0;
    let mut copy_from = 0;
    while i < n {
        let b = bytes[i];
        // ASCII delimiters (< 0x80) cannot appear inside multi-byte UTF-8 sequences.
        if b == b'['
            && let Some(rel_br) = bytes[i + 1..].iter().position(|&c| c == b']')
        {
            let close_br = i + 1 + rel_br;
            if close_br + 1 < n
                && bytes[close_br + 1] == b'('
                && let Some(rel_pr) = bytes[close_br + 2..].iter().position(|&c| c == b')')
            {
                let close_pr = close_br + 2 + rel_pr;
                out.push_str(&raw[copy_from..i]);
                push_stripped_link_label(&raw[i + 1..close_br], out);
                i = close_pr + 1;
                copy_from = i;
                continue;
            }
        }
        if i + 1 < n && ((b == b'*' && bytes[i + 1] == b'*') || (b == b'_' && bytes[i + 1] == b'_')) {
            out.push_str(&raw[copy_from..i]);
            i += 2;
            copy_from = i;
            continue;
        }
        if b == b'`' {
            out.push_str(&raw[copy_from..i]);
            i += 1;
            copy_from = i;
            continue;
        }
        if b == b'*' {
            let prev_space = i == 0
                || (bytes[i - 1] < 0x80 && (bytes[i - 1] as char).is_whitespace())
                || (bytes[i - 1] >= 0x80 && raw[..i].chars().next_back().is_some_and(char::is_whitespace));
            let next_space = i + 1 >= n
                || (bytes[i + 1] < 0x80 && (bytes[i + 1] as char).is_whitespace())
                || (bytes[i + 1] >= 0x80 && raw[i + 1..].chars().next().is_some_and(char::is_whitespace));
            if !(prev_space && next_space) {
                out.push_str(&raw[copy_from..i]);
                i += 1;
                copy_from = i;
                continue;
            }
        }
        i += 1;
    }
    out.push_str(&raw[copy_from..]);
}

/// Strips inline Markdown delimiters (`**`, `__`, `*`, `` ` ``, `[label](url)`) cleanly.
pub fn strip_inline_md(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    strip_inline_md_into(raw, &mut out);
    out
}

// Splits a leading `**Bold Title:** rest` span for highlighted list headers.
fn split_bold_lead(raw: &str) -> (Option<String>, String) {
    let t = raw.trim_start();
    if let Some(after) = t.strip_prefix("**")
        && let Some(end) = after.find("**")
    {
        let lead_raw = after[..end].trim();
        let rest_raw = after[end + 2..].trim_start();
        if !lead_raw.is_empty() && lead_raw.len() <= 84 {
            let mut lead = String::with_capacity(lead_raw.len() + 1);
            strip_inline_md_into(lead_raw, &mut lead);
            let rest = if let Some(r) = rest_raw.strip_prefix(':') {
                lead.push(':');
                r.trim_start()
            } else {
                rest_raw
            };
            return (Some(lead), strip_inline_md(rest));
        }
    }
    (None, strip_inline_md(t))
}

fn parse_markdown(src: &str) -> Vec<Block> {
    let mut lines = src.lines().peekable();
    let mut blocks = Vec::new();
    let mut inline_scratch = String::new();

    while blocks.len() < MAX_BLOCKS {
        let Some(raw) = lines.next() else {
            break;
        };
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            continue;
        }

        // Fenced code block ```lang
        if let Some(fence_rest) = trimmed.strip_prefix("```") {
            let lang = fence_rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            let mut code = String::new();
            let mut line_count = 0;
            for code_line in lines.by_ref() {
                if code_line.trim_start().starts_with("```") {
                    break;
                }
                if line_count < MAX_CODE_LINES {
                    if line_count > 0 {
                        code.push('\n');
                    }
                    code.push_str(code_line);
                    line_count += 1;
                }
            }
            blocks.push(Block::Code { lang, code });
            continue;
        }

        // Headings #, ##, ###
        if let Some(h) = trimmed.strip_prefix("### ") {
            blocks.push(Block::Heading {
                level: 3,
                text: strip_inline_md(h.trim()),
            });
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("## ") {
            blocks.push(Block::Heading {
                level: 2,
                text: strip_inline_md(h.trim()),
            });
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("# ") {
            blocks.push(Block::Heading {
                level: 1,
                text: strip_inline_md(h.trim()),
            });
            continue;
        }

        // Horizontal rule
        if is_rule_line(trimmed) {
            blocks.push(Block::Rule);
            continue;
        }

        // Markdown pipe table (header + separator + rows)
        if trimmed.contains('|') && lines.peek().is_some_and(|next| is_table_sep(next.trim())) {
            let headers = split_table_cells(trimmed);
            lines.next();
            let mut rows = Vec::new();
            while rows.len() < 16 {
                let Some(next_raw) = lines.peek() else {
                    break;
                };
                let r = next_raw.trim();
                if r.is_empty() || !r.contains('|') {
                    break;
                }
                rows.push(split_table_cells(r));
                lines.next();
            }
            blocks.push(Block::Table { headers, rows });
            continue;
        }

        // Blockquote `> `
        if let Some(q) = trimmed.strip_prefix("> ") {
            let mut joined = strip_inline_md(q.trim());
            while let Some(next_raw) = lines.peek() {
                if let Some(q2) = next_raw.trim().strip_prefix("> ") {
                    strip_inline_md_into(q2.trim(), &mut inline_scratch);
                    joined.push('\n');
                    joined.push_str(&inline_scratch);
                    lines.next();
                } else {
                    break;
                }
            }
            blocks.push(Block::Quote(joined));
            continue;
        }

        // Unordered bullet (`- `, `* `, `+ `)
        if let Some(b) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("+ "))
        {
            let (lead, body) = split_bold_lead(b);
            blocks.push(Block::Bullet {
                marker: String::from("*"),
                lead,
                body,
            });
            continue;
        }

        // Ordered numbered list (`1. `, `2) `)
        if let Some((marker, rest)) = parse_numbered_prefix(trimmed) {
            let (lead, body) = split_bold_lead(rest);
            blocks.push(Block::Bullet { marker, lead, body });
            continue;
        }

        // Plain paragraph (coalesce consecutive non-special lines)
        let mut para = strip_inline_md(trimmed);
        while para.len() < 900 {
            let Some(next_raw) = lines.peek() else {
                break;
            };
            let nxt = next_raw.trim();
            if nxt.is_empty()
                || nxt.starts_with("```")
                || nxt.starts_with("# ")
                || nxt.starts_with("## ")
                || nxt.starts_with("### ")
                || nxt.starts_with("- ")
                || nxt.starts_with("* ")
                || nxt.starts_with("+ ")
                || nxt.starts_with("> ")
                || is_rule_line(nxt)
                || parse_numbered_prefix(nxt).is_some()
            {
                break;
            }
            if nxt.contains('|') {
                let mut ahead = lines.clone();
                ahead.next();
                if ahead.peek().is_some_and(|after| is_table_sep(after.trim())) {
                    break;
                }
            }
            strip_inline_md_into(nxt, &mut inline_scratch);
            para.push(' ');
            para.push_str(&inline_scratch);
            lines.next();
        }
        blocks.push(Block::Paragraph(para));
    }

    blocks
}

fn eq_any_ascii_ci(op: &str, opts: &[&str]) -> bool {
    opts.iter().any(|candidate| op.eq_ignore_ascii_case(candidate))
}

/// Color of one line of source code.
pub fn code_color(line: &str, is_asm: bool) -> Color {
    let p = palette();
    let t = line.trim_start();
    if t.starts_with("//") || (is_asm && t.starts_with(';')) || t.starts_with('#') {
        return p.label_secondary;
    }
    if is_asm {
        if t.ends_with(':') {
            return p.orange;
        }
        let op = t.split_whitespace().next().unwrap_or("");
        return match op.len() {
            2 => {
                if eq_any_ascii_ci(op, &["je", "jg", "jl"]) {
                    p.pink
                } else if op.eq_ignore_ascii_case("or") {
                    p.teal
                } else {
                    p.label
                }
            }
            3 => {
                if eq_any_ascii_ci(op, &["mov", "lea", "add", "sub", "xor", "and", "shl", "shr", "inc", "dec", "cmp", "nop", "pop"]) {
                    p.teal
                } else if eq_any_ascii_ci(op, &["ret", "jmp", "jne", "jge", "jle"]) {
                    p.pink
                } else {
                    p.label
                }
            }
            4 => {
                if eq_any_ascii_ci(op, &["imul", "test", "push"]) {
                    p.teal
                } else if op.eq_ignore_ascii_case("call") {
                    p.pink
                } else {
                    p.label
                }
            }
            5 if op.eq_ignore_ascii_case("pause") => p.teal,
            _ => p.label,
        };
    }
    let first = t.split(|c: char| !c.is_ascii_alphanumeric() && c != '_').next().unwrap_or("");
    match first {
        "fn" | "pub" | "struct" | "enum" | "impl" | "trait" | "use" | "mod" | "const" | "static" | "type"
        | "unsafe" | "async" | "def" | "class" | "function" => p.pink,
        "let" | "mut" | "var" | "return" | "if" | "else" | "for" | "while" | "loop" | "match" | "break"
        | "continue" => p.teal,
        _ if t.contains('"') => p.orange,
        _ => p.label,
    }
}

fn lang_is_asm(lang: &str) -> bool {
    matches!(lang, "asm" | "x86" | "x86_64" | "nasm" | "intel" | "s")
}

fn lang_is_runnable(lang: &str) -> bool {
    lang_is_asm(lang) || matches!(lang, "cranscript" | "cs" | "script" | "js")
}

/// One code card of a document.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Snippet {
    pub code: String,
    pub is_asm: bool,
    /// Ending of a file with this code.
    pub ending: &'static str,
}

/// What the buttons on a code card do.
#[derive(Clone)]
pub struct CodeActions {
    pub run: Rc<dyn Fn(&Snippet)>,
    pub open: Rc<dyn Fn(&Snippet)>,
}

/// Document in the type size `base`.
#[composable(no_skip)]
pub fn Document(source: String, base: f32, actions: CodeActions) {
    let cache = remember(|| RefCell::new((String::new(), Rc::<[Rc<Block>]>::from([]))));
    let blocks = cache.with(|cell| {
        let mut entry = cell.borrow_mut();
        if entry.0 != source || entry.1.is_empty() {
            entry.0.clear();
            entry.0.push_str(&source);
            entry.1 = parse_markdown(&source).into_iter().map(Rc::new).collect();
        }
        Rc::clone(&entry.1)
    });
    Column(
        Modifier::empty().fill_max_width(),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            for block in blocks.iter() {
                draw(block, base, &actions);
            }
        },
    );
}

fn draw(block: &Rc<Block>, base: f32, actions: &CodeActions) {
    let p = palette();
    match &**block {
        Block::Heading { level, text: title } => {
            let size = match level {
                1 => base + 7.0,
                2 => base + 4.0,
                _ => base + 1.0,
            };
            let above = if *level == 1 { space::S } else { space::XS };
            Text(title.clone(), Modifier::empty().padding_each(0.0, above, 0.0, 0.0), strong(p.label, size));
        }
        Block::Code { lang, code } => code_card(lang, code, base, actions),
        Block::Bullet { .. } => {
            let block = Rc::clone(block);
            Row(
                Modifier::empty().fill_max_width().padding_each(space::XS, 0.0, 0.0, 0.0),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                move || {
                    let Block::Bullet { marker, lead, body } = &*block else {
                        return;
                    };
                    let mark = if marker == "*" { "\u{2022}" } else { marker.as_str() };
                    Text(mark.to_owned(), Modifier::empty(), text(p.label_secondary, base));
                    let mut line = AnnotatedString::builder();
                    if let Some(lead) = lead {
                        line = line.push_style(strong(p.label, base).span_style).append(lead).pop();
                        if !body.is_empty() {
                            line = line.append(" ");
                        }
                    }
                    let line = line.append(body).to_annotated_string();
                    Text(line, Modifier::empty().weight(1.0), text(p.label, base));
                },
            );
        }
        Block::Quote(quote) => {
            let quote = quote.clone();
            // The line at the left has the height of the quote.
            let line = Modifier::empty().fill_max_width().draw_behind(move |scope| {
                let height = scope.size().height;
                let bar = Rect { x: 0.0, y: 0.0, width: 3.0, height };
                scope.draw_round_rect_at(bar, Brush::solid(p.label_tertiary), CornerRadii::uniform(1.5));
            });
            Text(quote, line.padding_each(space::M, 0.0, 0.0, 0.0), text(p.label_secondary, base));
        }
        Block::Table { .. } => table(Rc::clone(block), base),
        Block::Rule => Separator(0.0),
        Block::Paragraph(paragraph) => {
            Text(paragraph.clone(), Modifier::empty(), text(p.label, base));
        }
    }
}

fn code_card(lang: &str, code_text: &str, base: f32, actions: &CodeActions) {
    let p = palette();
    let is_asm = lang_is_asm(lang);
    let ending = match lang {
        _ if is_asm => "asm",
        "rust" | "rs" => "rs",
        _ => "cs",
    };
    let name = if lang.is_empty() { String::from("code") } else { String::from(lang) };
    let runnable = lang_is_runnable(lang);
    let snippet = Rc::new(Snippet { code: String::from(code_text), is_asm, ending });
    let actions = actions.clone();
    Column(
        Modifier::empty()
            .fill_max_width()
            .background(p.field)
            .rounded_corners(radius::ROW)
            .border(1.0, p.separator, RoundedCornerShape::uniform(radius::ROW))
            .padding_symmetric(space::M, space::S),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            let (name, bar, actions) = (name.clone(), Rc::clone(&snippet), actions.clone());
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    Text(name.clone(), Modifier::empty().weight(1.0), text(p.label_secondary, size::SMALL));
                    if runnable {
                        let (run, code) = (Rc::clone(&actions.run), Rc::clone(&bar));
                        PushButton("code:run".into(), "Run".into(), ButtonKind::Normal, true, move || run(&code));
                    }
                    let (open, code) = (Rc::clone(&actions.open), Rc::clone(&bar));
                    PushButton("code:open".into(), "Open in Editor".into(), ButtonKind::Normal, true, move || open(&code));
                },
            );
            let lines = Rc::clone(&snippet);
            Column(Modifier::empty().fill_max_width(), ColumnSpec::default(), move || {
                for line in lines.code.lines() {
                    let shown = if line.is_empty() { " " } else { line };
                    Text(shown.to_owned(), Modifier::empty(), code(code_color(line, is_asm), base - 1.0));
                }
            });
        },
    );
}

fn table(block: Rc<Block>, base: f32) {
    let p = palette();
    Column(
        Modifier::empty()
            .fill_max_width()
            .background(p.group)
            .rounded_corners(radius::ROW)
            .border(1.0, p.separator, RoundedCornerShape::uniform(radius::ROW)),
        ColumnSpec::default(),
        move || {
            let Block::Table { headers, rows } = &*block else {
                return;
            };
            table_row(headers, strong(p.label, base - 1.0));
            for row in rows {
                Separator(0.0);
                table_row(row, text(p.label, base - 1.0));
            }
        },
    );
}

fn table_row(cells: &[String], style: TextStyle) {
    let cells = cells.to_vec();
    Row(
        Modifier::empty().fill_max_width().padding_symmetric(space::M, 6.0),
        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::M)),
        move || {
            for cell in &cells {
                Text(cell.clone(), Modifier::empty().weight(1.0), style.clone());
            }
        },
    );
}

#[cfg(test)]
#[path = "tests/document_tests.rs"]
mod tests;
