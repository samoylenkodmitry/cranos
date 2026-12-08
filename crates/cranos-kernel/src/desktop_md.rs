//! Pure-Rust bare-metal Markdown parser and Cranpose renderer for CranOS v0.20.
//!
//! Renders headings, inline-cleaned paragraphs, bold-lead bullet and numbered lists,
//! blockquotes, horizontal rules, aligned tables, and syntax-tinted fenced code cards
//! with clickable `Run` and `Open in Code` actions.

use alloc::format;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranpose::prelude::*;

use crate::desktop_apps::{DeBtn, de_txt};
use crate::ui::{UiAction, UiShared};

const MAX_MD_BLOCKS: usize = 120;
const MAX_CODE_LINES: usize = 64;

#[derive(Clone)]
enum MdBlock {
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
pub fn strip_inline_md(raw: &str) -> String {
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

fn parse_markdown(src: &str) -> Vec<MdBlock> {
    let lines: Vec<&str> = src.lines().collect();
    let mut blocks = Vec::new();
    let mut i = 0;

    while i < lines.len() && blocks.len() < MAX_MD_BLOCKS {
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
            blocks.push(MdBlock::Code {
                lang,
                code: code_lines.join("\n"),
            });
            continue;
        }

        // Headings #, ##, ###
        if let Some(h) = trimmed.strip_prefix("### ") {
            blocks.push(MdBlock::Heading {
                level: 3,
                text: strip_inline_md(h.trim()),
            });
            i += 1;
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("## ") {
            blocks.push(MdBlock::Heading {
                level: 2,
                text: strip_inline_md(h.trim()),
            });
            i += 1;
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("# ") {
            blocks.push(MdBlock::Heading {
                level: 1,
                text: strip_inline_md(h.trim()),
            });
            i += 1;
            continue;
        }

        // Horizontal rule
        if is_rule_line(trimmed) {
            blocks.push(MdBlock::Rule);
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
            blocks.push(MdBlock::Table { headers, rows });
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
            blocks.push(MdBlock::Quote(joined));
            continue;
        }

        // Unordered bullet (`- `, `* `, `+ `)
        if let Some(b) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("+ "))
        {
            let (lead, body) = split_bold_lead(b);
            blocks.push(MdBlock::Bullet {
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
            blocks.push(MdBlock::Bullet { marker, lead, body });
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
        blocks.push(MdBlock::Paragraph(para));
    }

    blocks
}

/// Returns a subtle syntax-tinted foreground color for one source code line.
pub fn code_line_color(line: &str, is_asm: bool) -> Color {
    let t = line.trim_start();
    if t.starts_with("//") || (is_asm && t.starts_with(';')) || t.starts_with('#') {
        return Color::from_rgb_u8(116, 148, 134);
    }
    if is_asm {
        let op = t.split_whitespace().next().unwrap_or("").to_ascii_lowercase();
        if t.ends_with(':') {
            return Color::from_rgb_u8(251, 191, 36);
        }
        if matches!(
            op.as_str(),
            "mov" | "lea" | "add" | "sub" | "imul" | "xor" | "and" | "or" | "shl" | "shr" | "inc"
                | "dec" | "cmp" | "test" | "push" | "pop" | "nop" | "pause"
        ) {
            return Color::from_rgb_u8(125, 211, 252);
        }
        if matches!(op.as_str(), "ret" | "jmp" | "je" | "jne" | "jg" | "jl" | "jge" | "jle" | "call")
        {
            return Color::from_rgb_u8(244, 114, 182);
        }
        return Color::from_rgb_u8(226, 238, 252);
    }
    let first = t
        .split(|c: char| !c.is_ascii_alphanumeric() && c != '_')
        .next()
        .unwrap_or("");
    if matches!(
        first,
        "fn" | "pub" | "struct" | "enum" | "impl" | "trait" | "use" | "mod" | "const" | "static"
            | "type" | "unsafe" | "async" | "def" | "class" | "function"
    ) {
        return Color::from_rgb_u8(196, 181, 253);
    }
    if matches!(
        first,
        "let" | "mut" | "var" | "return" | "if" | "else" | "for" | "while" | "loop" | "match"
            | "break" | "continue"
    ) {
        return Color::from_rgb_u8(125, 211, 252);
    }
    if t.contains('"') {
        return Color::from_rgb_u8(253, 224, 138);
    }
    Color::from_rgb_u8(222, 234, 248)
}

fn lang_is_asm(lang: &str) -> bool {
    matches!(lang, "asm" | "x86" | "x86_64" | "nasm" | "intel" | "s")
}

fn lang_is_runnable(lang: &str) -> bool {
    lang_is_asm(lang) || matches!(lang, "cranscript" | "cs" | "script" | "js")
}

/// Renders structured Markdown with syntax-tinted fenced code cards and direct `Code Studio` actions.
#[composable(no_skip)]
pub fn MarkdownView(
    text: String,
    accent: Color,
    base_size: f32,
    shared: Rc<RefCell<UiShared>>,
) {
    let blocks = parse_markdown(&text);
    let text_primary = Color::from_rgb_u8(232, 240, 252);
    let text_bright = Color::from_rgb_u8(248, 251, 255);
    let text_muted = Color::from_rgb_u8(142, 160, 188);
    let s_root = Rc::clone(&shared);

    Column(
        Modifier::empty().fill_max_width(),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(6.0)),
        move || {
            for blk in &blocks {
                match blk {
                    MdBlock::Heading { level, text: htxt } => {
                        let (sz, col) = match level {
                            1 => (base_size + 4.5, text_bright),
                            2 => (base_size + 2.2, accent),
                            _ => (base_size + 0.8, Color::from_rgb_u8(186, 218, 248)),
                        };
                        let h = htxt.clone();
                        let lv = *level;
                        Column(
                            Modifier::empty()
                                .fill_max_width()
                                .padding_each(0.0, if lv == 1 { 4.0 } else { 2.0 }, 0.0, 1.0),
                            ColumnSpec::default()
                                .vertical_arrangement(LinearArrangement::spaced_by(3.0)),
                            move || {
                                Text(h.clone(), Modifier::empty(), de_txt(col, sz));
                                if lv <= 2 {
                                    Box(
                                        Modifier::empty()
                                            .fill_max_width()
                                            .height(1.0)
                                            .background(if lv == 1 {
                                                accent.with_alpha(0.42)
                                            } else {
                                                Color::from_rgb_u8(34, 48, 74)
                                            }),
                                        BoxSpec::default(),
                                        || {},
                                    );
                                }
                            },
                        );
                    }
                    MdBlock::Code { lang, code } => {
                        let lg = if lang.is_empty() {
                            String::from("code")
                        } else {
                            lang.clone()
                        };
                        let is_asm = lang_is_asm(lang);
                        let runnable = lang_is_runnable(lang);
                        let cd = code.clone();
                        let cd_hdr = code.clone();
                        let lg_hdr = lg.clone();
                        let s_card = Rc::clone(&s_root);
                        Column(
                            Modifier::empty()
                                .fill_max_width()
                                .background(Color::from_rgb_u8(8, 13, 24))
                                .rounded_corners(8.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(40, 56, 84),
                                    RoundedCornerShape::uniform(8.0),
                                )
                                .clip_to_bounds(),
                            ColumnSpec::default(),
                            move || {
                                let s_open = Rc::clone(&s_card);
                                let s_run = Rc::clone(&s_card);
                                let l_disp = lg_hdr.clone();
                                let c_open = cd_hdr.clone();
                                let c_run = cd_hdr.clone();
                                let ext = if is_asm {
                                    "asm"
                                } else if l_disp == "rust" || l_disp == "rs" {
                                    "rs"
                                } else {
                                    "cs"
                                };
                                Row(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(Color::from_rgb_u8(16, 24, 40))
                                        .padding_symmetric(10.0, 4.5),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::SpaceBetween)
                                        .vertical_alignment(VerticalAlignment::CenterVertically),
                                    move || {
                                        Text(
                                            l_disp.to_ascii_uppercase(),
                                            Modifier::empty(),
                                            de_txt(accent, 10.0),
                                        );
                                        let so = Rc::clone(&s_open);
                                        let sr = Rc::clone(&s_run);
                                        let co = c_open.clone();
                                        let cr = c_run.clone();
                                        Row(
                                            Modifier::empty(),
                                            RowSpec::default().horizontal_arrangement(
                                                LinearArrangement::spaced_by(6.0),
                                            ),
                                            move || {
                                                if runnable {
                                                    let sr2 = Rc::clone(&sr);
                                                    let cr2 = cr.clone();
                                                    DeBtn(
                                                        String::from("Run"),
                                                        Color::from_rgb_u8(16, 84, 62),
                                                        text_bright,
                                                        move || {
                                                            sr2.borrow_mut().actions.push(
                                                                UiAction::RunCodeSnippet {
                                                                    code: cr2.clone(),
                                                                    is_asm,
                                                                },
                                                            );
                                                        },
                                                    );
                                                }
                                                let so2 = Rc::clone(&so);
                                                let co2 = co.clone();
                                                DeBtn(
                                                    String::from("Open in Code"),
                                                    Color::from_rgb_u8(28, 40, 62),
                                                    Color::from_rgb_u8(244, 114, 182),
                                                    move || {
                                                        so2.borrow_mut().actions.push(
                                                            UiAction::OpenSnippetInEditor {
                                                                name: format!("snippet.{}", ext),
                                                                code: co2.clone(),
                                                                is_asm,
                                                            },
                                                        );
                                                    },
                                                );
                                            },
                                        );
                                    },
                                );
                                let cd_body = cd.clone();
                                Column(
                                    Modifier::empty().fill_max_width().padding_symmetric(10.0, 7.0),
                                    ColumnSpec::default()
                                        .vertical_arrangement(LinearArrangement::spaced_by(1.5)),
                                    move || {
                                        for ln in cd_body.lines() {
                                            let col = code_line_color(ln, is_asm);
                                            Text(
                                                if ln.is_empty() {
                                                    String::from(" ")
                                                } else {
                                                    String::from(ln)
                                                },
                                                Modifier::empty(),
                                                de_txt(col, (base_size - 1.0).max(11.0)),
                                            );
                                        }
                                    },
                                );
                            },
                        );
                    }
                    MdBlock::Bullet { marker, lead, body } => {
                        let mk = marker.clone();
                        let ld = lead.clone();
                        let bd = body.clone();
                        Row(
                            Modifier::empty()
                                .fill_max_width()
                                .padding_each(6.0, 0.0, 0.0, 0.0),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::spaced_by(8.0)),
                            move || {
                                if mk == "*" {
                                    Box(
                                        Modifier::empty()
                                            .padding_each(0.0, 6.0, 0.0, 0.0),
                                        BoxSpec::default(),
                                        move || {
                                            Box(
                                                Modifier::empty()
                                                    .size_points(5.5, 5.5)
                                                    .background(accent)
                                                    .rounded_corners(3.0),
                                                BoxSpec::default(),
                                                || {},
                                            );
                                        },
                                    );
                                } else {
                                    Text(mk.clone(), Modifier::empty(), de_txt(accent, base_size));
                                }
                                let ld_c = ld.clone();
                                let bd_c = bd.clone();
                                Column(
                                    Modifier::empty().weight(1.0),
                                    ColumnSpec::default()
                                        .vertical_arrangement(LinearArrangement::spaced_by(1.5)),
                                    move || {
                                        if let Some(ref title) = ld_c {
                                            Text(
                                                title.clone(),
                                                Modifier::empty(),
                                                de_txt(text_bright, base_size),
                                            );
                                        }
                                        if !bd_c.is_empty() {
                                            Text(
                                                bd_c.clone(),
                                                Modifier::empty(),
                                                de_txt(text_primary, base_size),
                                            );
                                        }
                                    },
                                );
                            },
                        );
                    }
                    MdBlock::Quote(q) => {
                        let qt = q.clone();
                        Row(
                            Modifier::empty()
                                .fill_max_width()
                                .background(accent.with_alpha(0.08))
                                .rounded_corners(6.0)
                                .padding_symmetric(10.0, 6.0),
                            RowSpec::default()
                                .horizontal_arrangement(LinearArrangement::spaced_by(8.0)),
                            move || {
                                Box(
                                    Modifier::empty()
                                        .width(3.0)
                                        .height(18.0)
                                        .background(accent)
                                        .rounded_corners(2.0),
                                    BoxSpec::default(),
                                    || {},
                                );
                                Text(
                                    qt.clone(),
                                    Modifier::empty().weight(1.0),
                                    de_txt(text_muted, (base_size - 0.5).max(11.0)),
                                );
                            },
                        );
                    }
                    MdBlock::Table { headers, rows } => {
                        let hd = headers.clone();
                        let rw = rows.clone();
                        Column(
                            Modifier::empty()
                                .fill_max_width()
                                .background(Color::from_rgb_u8(10, 16, 28))
                                .rounded_corners(7.0)
                                .border(
                                    1.0,
                                    Color::from_rgb_u8(34, 48, 72),
                                    RoundedCornerShape::uniform(7.0),
                                )
                                .clip_to_bounds(),
                            ColumnSpec::default(),
                            move || {
                                let hd2 = hd.clone();
                                Row(
                                    Modifier::empty()
                                        .fill_max_width()
                                        .background(Color::from_rgb_u8(18, 28, 46))
                                        .padding_symmetric(8.0, 5.0),
                                    RowSpec::default()
                                        .horizontal_arrangement(LinearArrangement::spaced_by(8.0)),
                                    move || {
                                        for c in &hd2 {
                                            Text(
                                                c.clone(),
                                                Modifier::empty().weight(1.0),
                                                de_txt(accent, (base_size - 1.5).max(10.5)),
                                            );
                                        }
                                    },
                                );
                                for (ri, r) in rw.iter().enumerate() {
                                    let cells = r.clone();
                                    let bg = if ri % 2 == 0 {
                                        Color::from_rgb_u8(11, 17, 30)
                                    } else {
                                        Color::from_rgb_u8(14, 21, 36)
                                    };
                                    Row(
                                        Modifier::empty()
                                            .fill_max_width()
                                            .background(bg)
                                            .padding_symmetric(8.0, 4.0),
                                        RowSpec::default().horizontal_arrangement(
                                            LinearArrangement::spaced_by(8.0),
                                        ),
                                        move || {
                                            for c in &cells {
                                                Text(
                                                    c.clone(),
                                                    Modifier::empty().weight(1.0),
                                                    de_txt(
                                                        text_primary,
                                                        (base_size - 1.5).max(10.5),
                                                    ),
                                                );
                                            }
                                        },
                                    );
                                }
                            },
                        );
                    }
                    MdBlock::Rule => {
                        Box(
                            Modifier::empty()
                                .fill_max_width()
                                .height(1.0)
                                .background(Color::from_rgb_u8(36, 50, 76)),
                            BoxSpec::default(),
                            || {},
                        );
                    }
                    MdBlock::Paragraph(p) => {
                        Text(p.clone(), Modifier::empty(), de_txt(text_primary, base_size));
                    }
                }
            }
        },
    );
}
