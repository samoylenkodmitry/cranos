//! Markdown document with code cards. The chat, the library and the web reader show their text
//! with it. The editor takes the color of its lines from here.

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
        let marker = format!("{}.", &line[..i]);
        return Some((marker, line[i + 2..].trim_start()));
    }
    None
}

/// Strips inline Markdown delimiters (`**`, `__`, `*`, `` ` ``, `[label](url)`) cleanly.
fn strip_inline_md(raw: &str) -> String {
    let chars: Vec<char> = raw.chars().collect();
    let n = chars.len();
    let mut out = String::with_capacity(raw.len());
    let mut i = 0;
    while i < n {
        // Inline link `[label](url)` -> `label`
        if chars[i] == '['
            && let Some(close_br) = (i + 1..n).find(|&k| chars[k] == ']')
            && close_br + 1 < n
            && chars[close_br + 1] == '('
            && let Some(close_pr) = (close_br + 2..n).find(|&k| chars[k] == ')')
        {
            for &c in &chars[i + 1..close_br] {
                if c != '*' && c != '`' {
                    out.push(c);
                }
            }
            i = close_pr + 1;
            continue;
        }
        // Bold `**` or `__`
        if i + 1 < n && ((chars[i] == '*' && chars[i + 1] == '*') || (chars[i] == '_' && chars[i + 1] == '_')) {
            i += 2;
            continue;
        }
        // Inline code backtick
        if chars[i] == '`' {
            i += 1;
            continue;
        }
        // Italic `*word*` (avoid eating math operators surrounded by spaces)
        if chars[i] == '*' {
            let prev_space = i == 0 || chars[i - 1].is_whitespace();
            let next_space = i + 1 >= n || chars[i + 1].is_whitespace();
            if !(prev_space && next_space) {
                i += 1;
                continue;
            }
        }
        out.push(chars[i]);
        i += 1;
    }
    out
}

/// Splits a leading `**Bold Title:** rest` span for highlighted list headers.
fn split_bold_lead(raw: &str) -> (Option<String>, String) {
    let t = raw.trim_start();
    if let Some(after) = t.strip_prefix("**")
        && let Some(end) = after.find("**")
    {
        let lead_raw = after[..end].trim();
        let rest_raw = after[end + 2..].trim_start();
        if !lead_raw.is_empty() && lead_raw.len() <= 84 {
            let (lead, rest) = if let Some(r) = rest_raw.strip_prefix(':') {
                (format!("{}:", strip_inline_md(lead_raw)), r.trim_start())
            } else {
                (strip_inline_md(lead_raw), rest_raw)
            };
            return (Some(lead), strip_inline_md(rest));
        }
    }
    (None, strip_inline_md(t))
}

fn parse_markdown(src: &str) -> Vec<Block> {
    let lines: Vec<&str> = src.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0;

    while i < lines.len() && blocks.len() < MAX_BLOCKS {
        let raw = lines[i];
        let trimmed = raw.trim();
        if trimmed.is_empty() {
            i += 1;
            continue;
        }

        // Fenced code block ```lang
        if let Some(fence_rest) = trimmed.strip_prefix("```") {
            let lang = fence_rest
                .split_whitespace()
                .next()
                .unwrap_or("")
                .to_ascii_lowercase();
            i += 1;
            let mut code_lines = Vec::new();
            while i < lines.len() {
                if lines[i].trim_start().starts_with("```") {
                    i += 1;
                    break;
                }
                if code_lines.len() < MAX_CODE_LINES {
                    code_lines.push(lines[i]);
                }
                i += 1;
            }
            blocks.push(Block::Code {
                lang,
                code: code_lines.join("\n"),
            });
            continue;
        }

        // Headings #, ##, ###
        if let Some(h) = trimmed.strip_prefix("### ") {
            blocks.push(Block::Heading {
                level: 3,
                text: strip_inline_md(h.trim()),
            });
            i += 1;
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("## ") {
            blocks.push(Block::Heading {
                level: 2,
                text: strip_inline_md(h.trim()),
            });
            i += 1;
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("# ") {
            blocks.push(Block::Heading {
                level: 1,
                text: strip_inline_md(h.trim()),
            });
            i += 1;
            continue;
        }

        // Horizontal rule
        if is_rule_line(trimmed) {
            blocks.push(Block::Rule);
            i += 1;
            continue;
        }

        // Markdown pipe table (header + separator + rows)
        if trimmed.contains('|') && i + 1 < lines.len() && is_table_sep(lines[i + 1].trim()) {
            let headers = split_table_cells(trimmed);
            i += 2;
            let mut rows = Vec::new();
            while i < lines.len() && rows.len() < 16 {
                let r = lines[i].trim();
                if r.is_empty() || !r.contains('|') {
                    break;
                }
                rows.push(split_table_cells(r));
                i += 1;
            }
            blocks.push(Block::Table { headers, rows });
            continue;
        }

        // Blockquote `> `
        if let Some(q) = trimmed.strip_prefix("> ") {
            let mut joined = strip_inline_md(q.trim());
            i += 1;
            while i < lines.len() {
                if let Some(q2) = lines[i].trim().strip_prefix("> ") {
                    joined.push('\n');
                    joined.push_str(&strip_inline_md(q2.trim()));
                    i += 1;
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
            i += 1;
            continue;
        }

        // Ordered numbered list (`1. `, `2) `)
        if let Some((marker, rest)) = parse_numbered_prefix(trimmed) {
            let (lead, body) = split_bold_lead(rest);
            blocks.push(Block::Bullet { marker, lead, body });
            i += 1;
            continue;
        }

        // Plain paragraph (coalesce consecutive non-special lines)
        let mut para = strip_inline_md(trimmed);
        i += 1;
        while i < lines.len() && para.len() < 900 {
            let nxt = lines[i].trim();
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
                || (nxt.contains('|') && i + 1 < lines.len() && is_table_sep(lines[i + 1].trim()))
            {
                break;
            }
            para.push(' ');
            para.push_str(&strip_inline_md(nxt));
            i += 1;
        }
        blocks.push(Block::Paragraph(para));
    }

    blocks
}

/// Color of one line of source code.
pub fn code_color(line: &str, is_asm: bool) -> Color {
    let p = palette();
    let t = line.trim_start();
    if t.starts_with("//") || (is_asm && t.starts_with(';')) || t.starts_with('#') {
        return p.label_secondary;
    }
    if is_asm {
        let op = t.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
        return match op.as_str() {
            _ if t.ends_with(':') => p.orange,
            "mov" | "lea" | "add" | "sub" | "imul" | "xor" | "and" | "or" | "shl" | "shr" | "inc" | "dec" | "cmp"
            | "test" | "push" | "pop" | "nop" | "pause" => p.teal,
            "ret" | "jmp" | "je" | "jne" | "jg" | "jl" | "jge" | "jle" | "call" => p.pink,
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
    let blocks = parse_markdown(&source);
    Column(
        Modifier::empty().fill_max_width(),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            for block in &blocks {
                draw(block, base, &actions);
            }
        },
    );
}

fn draw(block: &Block, base: f32, actions: &CodeActions) {
    let p = palette();
    match block {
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
        Block::Bullet { marker, lead, body } => {
            let (marker, lead, body) = (marker.clone(), lead.clone(), body.clone());
            Row(
                Modifier::empty().fill_max_width().padding_each(space::XS, 0.0, 0.0, 0.0),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                move || {
                    let mark = if marker == "*" { "\u{2022}" } else { &marker };
                    Text(mark.to_owned(), Modifier::empty(), text(p.label_secondary, base));
                    let mut line = AnnotatedString::builder();
                    if let Some(lead) = &lead {
                        line = line.push_style(strong(p.label, base).span_style).append(lead).pop();
                        if !body.is_empty() {
                            line = line.append(" ");
                        }
                    }
                    let line = line.append(&body).to_annotated_string();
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
        Block::Table { headers, rows } => table(headers, rows, base),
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
    let name = if lang.is_empty() { "code".to_owned() } else { lang.to_owned() };
    let runnable = lang_is_runnable(lang);
    let snippet = Rc::new(Snippet { code: code_text.to_owned(), is_asm, ending });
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

fn table(headers: &[String], rows: &[Vec<String>], base: f32) {
    let p = palette();
    let (headers, rows) = (headers.to_vec(), rows.to_vec());
    Column(
        Modifier::empty()
            .fill_max_width()
            .background(p.group)
            .rounded_corners(radius::ROW)
            .border(1.0, p.separator, RoundedCornerShape::uniform(radius::ROW)),
        ColumnSpec::default(),
        move || {
            table_row(&headers, strong(p.label, base - 1.0));
            for row in &rows {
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
mod tests {
    use super::*;

    #[test]
    fn a_document_keeps_the_order_and_the_kind_of_its_blocks() {
        let source = "# Title\n\nOne *line*\nof text.\n\n- **Lead:** body\n2. second\n\n> quoted\n\n\
                      | A | B |\n|---|---|\n| 1 | 2 |\n\n---\n\n```asm\nmov rax, 1\nret\n```\n";
        assert_eq!(
            parse_markdown(source),
            vec![
                Block::Heading { level: 1, text: "Title".into() },
                Block::Paragraph("One line of text.".into()),
                Block::Bullet { marker: "*".into(), lead: Some("Lead:".into()), body: "body".into() },
                Block::Bullet { marker: "2.".into(), lead: None, body: "second".into() },
                Block::Quote("quoted".into()),
                Block::Table { headers: vec!["A".into(), "B".into()], rows: vec![vec!["1".into(), "2".into()]] },
                Block::Rule,
                Block::Code { lang: "asm".into(), code: "mov rax, 1\nret".into() },
            ]
        );
    }

    #[test]
    fn a_code_block_without_an_end_keeps_the_text_that_arrived() {
        assert_eq!(
            parse_markdown("```rust\nfn main() {"),
            vec![Block::Code { lang: "rust".into(), code: "fn main() {".into() }]
        );
    }

    #[test]
    fn a_link_keeps_its_label() {
        assert_eq!(strip_inline_md("see [the **page**](https://example.org) now"), "see the page now");
    }
}
