//! Markdown document with code cards. The chat, the library and the web reader show their text
//! with it. The editor takes the color of its lines from here.

use std::borrow::Cow;
use std::cell::RefCell;
use std::rc::Rc;

use cranpose::prelude::*;
use cranpose::text::AnnotatedString;

use crate::controls::{ButtonKind, PushButtonStr, Separator};
use crate::theme::{code, palette, radius, size, space, strong, text};

const MAX_BLOCKS: usize = 120;
const MAX_CODE_LINES: usize = 64;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct BulletMarker {
    buf: [u8; 4],
    len: u8,
}

impl BulletMarker {
    const BULLET: Self = Self {
        buf: [b'*', 0, 0, 0],
        len: 1,
    };

    fn is_bullet(self) -> bool {
        self.len == 1 && self.buf[0] == b'*'
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..usize::from(self.len)]).unwrap_or("*")
    }
}

#[derive(Clone, Debug, PartialEq)]
enum RenderBlock {
    Heading {
        level: u8,
        text: AnnotatedString,
    },
    Code {
        #[cfg(test)]
        lang: Cow<'static, str>,
        lang_label: AnnotatedString,
        runnable: bool,
        snippet: Rc<Snippet>,
        lines: Rc<[AnnotatedString]>,
    },
    Bullet {
        #[cfg(test)]
        marker: BulletMarker,
        marker_text: AnnotatedString,
        #[cfg(test)]
        lead: Option<AnnotatedString>,
        #[cfg(test)]
        body: AnnotatedString,
        rendered: AnnotatedString,
    },
    Quote(AnnotatedString),
    Table {
        headers: Vec<AnnotatedString>,
        rows: Vec<Vec<AnnotatedString>>,
    },
    Rule,
    Paragraph(AnnotatedString),
}

#[cfg(test)]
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

/// Appends a trimmed table cell with inline Markdown delimiters stripped into `out` without
/// clearing existing content.
#[inline]
pub fn append_strip_table_cell_into(raw: &str, out: &mut String) {
    append_strip_inline_md_into(raw.trim(), out);
}

/// Formats a trimmed table cell with inline Markdown delimiters stripped into `out` (clearing first).
#[inline]
pub fn strip_table_cell_into(raw: &str, out: &mut String) {
    out.clear();
    append_strip_table_cell_into(raw, out);
}

fn split_table_cells_annotated(line: &str, scratch: &mut String) -> Vec<AnnotatedString> {
    let trimmed = line.trim().trim_matches('|');
    let count = trimmed.as_bytes().iter().filter(|&&b| b == b'|').count() + 1;
    let mut out = Vec::with_capacity(count);
    for cell in trimmed.split('|') {
        strip_table_cell_into(cell, scratch);
        out.push(if scratch.is_empty() {
            AnnotatedString::default()
        } else {
            AnnotatedString::from(scratch.as_str())
        });
    }
    out
}

fn canonical_code_lang(raw: &str) -> Cow<'static, str> {
    if raw.is_empty() {
        return Cow::Borrowed("");
    }
    const KNOWN: [&str; 18] = [
        "rust",
        "rs",
        "asm",
        "x86",
        "x86_64",
        "nasm",
        "intel",
        "s",
        "cranscript",
        "cs",
        "script",
        "js",
        "json",
        "sh",
        "bash",
        "python",
        "c",
        "cpp",
    ];
    for &lang in &KNOWN {
        if raw.eq_ignore_ascii_case(lang) {
            return Cow::Borrowed(lang);
        }
    }
    if raw.bytes().any(|b| b.is_ascii_uppercase()) {
        Cow::Owned(raw.to_ascii_lowercase())
    } else {
        Cow::Owned(String::from(raw))
    }
}

fn parse_numbered_prefix(line: &str) -> Option<(BulletMarker, &str)> {
    let bytes = line.as_bytes();
    let mut i = 0;
    while i < bytes.len() && i < 3 && bytes[i].is_ascii_digit() {
        i += 1;
    }
    if i > 0
        && i + 1 < bytes.len()
        && (bytes[i] == b'.' || bytes[i] == b')')
        && bytes[i + 1] == b' '
    {
        let mut buf = [0u8; 4];
        buf[..i].copy_from_slice(&bytes[..i]);
        buf[i] = b'.';
        return Some((
            BulletMarker {
                buf,
                len: (i + 1) as u8,
            },
            line[i + 2..].trim_start(),
        ));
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

/// Appends `raw` with inline Markdown delimiters (`**`, `__`, `*`, `` ` ``, `[label](url)`)
/// stripped directly into `out` without clearing existing content.
pub fn append_strip_inline_md_into(raw: &str, out: &mut String) {
    let bytes = raw.as_bytes();
    if !bytes
        .iter()
        .any(|&b| matches!(b, b'[' | b'*' | b'_' | b'`'))
    {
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
        if i + 1 < n && ((b == b'*' && bytes[i + 1] == b'*') || (b == b'_' && bytes[i + 1] == b'_'))
        {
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
                || (bytes[i - 1] >= 0x80
                    && raw[..i]
                        .chars()
                        .next_back()
                        .is_some_and(char::is_whitespace));
            let next_space = i + 1 >= n
                || (bytes[i + 1] < 0x80 && (bytes[i + 1] as char).is_whitespace())
                || (bytes[i + 1] >= 0x80
                    && raw[i + 1..].chars().next().is_some_and(char::is_whitespace));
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

/// Strips inline Markdown delimiters (`**`, `__`, `*`, `` ` ``, `[label](url)`) into `out`.
pub fn strip_inline_md_into(raw: &str, out: &mut String) {
    out.clear();
    append_strip_inline_md_into(raw, out);
}

/// Strips inline Markdown delimiters (`**`, `__`, `*`, `` ` ``, `[label](url)`) cleanly.
pub fn strip_inline_md(raw: &str) -> String {
    let mut out = String::with_capacity(raw.len());
    append_strip_inline_md_into(raw, &mut out);
    out
}

// Splits a leading `**Bold Title:** rest` span for highlighted list headers.
fn split_bold_lead_annotated(
    raw: &str,
    scratch: &mut String,
) -> (Option<AnnotatedString>, AnnotatedString) {
    let t = raw.trim_start();
    if let Some(after) = t.strip_prefix("**")
        && let Some(end) = after.find("**")
    {
        let lead_raw = after[..end].trim();
        let rest_raw = after[end + 2..].trim_start();
        if !lead_raw.is_empty() && lead_raw.len() <= 84 {
            scratch.clear();
            append_strip_inline_md_into(lead_raw, scratch);
            let rest = if let Some(r) = rest_raw.strip_prefix(':') {
                scratch.push(':');
                r.trim_start()
            } else {
                rest_raw
            };
            let lead = AnnotatedString::from(scratch.as_str());
            scratch.clear();
            append_strip_inline_md_into(rest, scratch);
            let body = if scratch.is_empty() {
                AnnotatedString::default()
            } else {
                AnnotatedString::from(scratch.as_str())
            };
            return (Some(lead), body);
        }
    }
    scratch.clear();
    append_strip_inline_md_into(t, scratch);
    let body = if scratch.is_empty() {
        AnnotatedString::default()
    } else {
        AnnotatedString::from(scratch.as_str())
    };
    (None, body)
}

fn build_bullet_block(
    marker: BulletMarker,
    lead: Option<AnnotatedString>,
    body: AnnotatedString,
    label_color: Color,
    base: f32,
) -> RenderBlock {
    let marker_text = if marker.is_bullet() {
        AnnotatedString::from("\u{2022}")
    } else {
        AnnotatedString::from(marker.as_str())
    };
    let rendered = if let Some(ref lead_text) = lead {
        let mut line = AnnotatedString::builder()
            .push_style(strong(label_color, base).span_style)
            .append(lead_text.text())
            .pop();
        if !body.text().is_empty() {
            line = line.append(" ");
        }
        line.append(body.text()).to_annotated_string()
    } else {
        body.clone()
    };
    RenderBlock::Bullet {
        #[cfg(test)]
        marker,
        marker_text,
        #[cfg(test)]
        lead,
        #[cfg(test)]
        body,
        rendered,
    }
}

fn parse_markdown_render(src: &str, label_color: Color, base: f32) -> Vec<RenderBlock> {
    let mut lines = src.lines().peekable();
    let mut blocks = Vec::with_capacity(8);
    let mut scratch = String::with_capacity(128);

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
            let raw_lang = fence_rest.split_whitespace().next().unwrap_or("");
            let lang = canonical_code_lang(raw_lang);
            let mut code = String::new();
            let mut code_lines = Vec::new();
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
                    code_lines.push(if code_line.is_empty() {
                        AnnotatedString::default()
                    } else {
                        AnnotatedString::from(code_line)
                    });
                    line_count += 1;
                }
            }
            let is_asm = lang_is_asm(&lang);
            let ending = match lang.as_ref() {
                _ if is_asm => "asm",
                "rust" | "rs" => "rs",
                _ => "cs",
            };
            let runnable = lang_is_runnable(&lang);
            let lang_label = if lang.is_empty() {
                AnnotatedString::from("code")
            } else {
                AnnotatedString::from(lang.as_ref())
            };
            let snippet = Rc::new(Snippet {
                code,
                is_asm,
                ending,
            });
            blocks.push(RenderBlock::Code {
                #[cfg(test)]
                lang,
                lang_label,
                runnable,
                snippet,
                lines: Rc::from(code_lines),
            });
            continue;
        }

        // Headings #, ##, ###
        if let Some(h) = trimmed.strip_prefix("### ") {
            strip_inline_md_into(h.trim(), &mut scratch);
            blocks.push(RenderBlock::Heading {
                level: 3,
                text: AnnotatedString::from(scratch.as_str()),
            });
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("## ") {
            strip_inline_md_into(h.trim(), &mut scratch);
            blocks.push(RenderBlock::Heading {
                level: 2,
                text: AnnotatedString::from(scratch.as_str()),
            });
            continue;
        }
        if let Some(h) = trimmed.strip_prefix("# ") {
            strip_inline_md_into(h.trim(), &mut scratch);
            blocks.push(RenderBlock::Heading {
                level: 1,
                text: AnnotatedString::from(scratch.as_str()),
            });
            continue;
        }

        // Horizontal rule
        if is_rule_line(trimmed) {
            blocks.push(RenderBlock::Rule);
            continue;
        }

        // Markdown pipe table (header + separator + rows)
        if trimmed.contains('|') && lines.peek().is_some_and(|next| is_table_sep(next.trim())) {
            let headers = split_table_cells_annotated(trimmed, &mut scratch);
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
                rows.push(split_table_cells_annotated(r, &mut scratch));
                lines.next();
            }
            blocks.push(RenderBlock::Table { headers, rows });
            continue;
        }

        // Blockquote `> `
        if let Some(q) = trimmed.strip_prefix("> ") {
            strip_inline_md_into(q.trim(), &mut scratch);
            while let Some(next_raw) = lines.peek() {
                if let Some(q2) = next_raw.trim().strip_prefix("> ") {
                    scratch.push('\n');
                    append_strip_inline_md_into(q2.trim(), &mut scratch);
                    lines.next();
                } else {
                    break;
                }
            }
            blocks.push(RenderBlock::Quote(AnnotatedString::from(scratch.as_str())));
            continue;
        }

        // Unordered bullet (`- `, `* `, `+ `)
        if let Some(b) = trimmed
            .strip_prefix("- ")
            .or_else(|| trimmed.strip_prefix("* "))
            .or_else(|| trimmed.strip_prefix("+ "))
        {
            let (lead, body) = split_bold_lead_annotated(b, &mut scratch);
            blocks.push(build_bullet_block(
                BulletMarker::BULLET,
                lead,
                body,
                label_color,
                base,
            ));
            continue;
        }

        // Ordered numbered list (`1. `, `2) `)
        if let Some((marker, rest)) = parse_numbered_prefix(trimmed) {
            let (lead, body) = split_bold_lead_annotated(rest, &mut scratch);
            blocks.push(build_bullet_block(marker, lead, body, label_color, base));
            continue;
        }

        // Plain paragraph (coalesce consecutive non-special lines)
        strip_inline_md_into(trimmed, &mut scratch);
        while scratch.len() < 900 {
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
            scratch.push(' ');
            append_strip_inline_md_into(nxt, &mut scratch);
            lines.next();
        }
        blocks.push(RenderBlock::Paragraph(AnnotatedString::from(
            scratch.as_str(),
        )));
    }

    blocks
}

#[cfg(test)]
fn parse_markdown(src: &str) -> Vec<Block> {
    parse_markdown_render(src, Color::WHITE, size::BODY)
        .into_iter()
        .map(|block| match block {
            RenderBlock::Heading { level, text } => Block::Heading {
                level,
                text: String::from(text.text()),
            },
            RenderBlock::Code { lang, snippet, .. } => Block::Code {
                lang: lang.into_owned(),
                code: snippet.code.clone(),
            },
            RenderBlock::Bullet {
                marker, lead, body, ..
            } => Block::Bullet {
                marker: String::from(marker.as_str()),
                lead: lead.map(|l| String::from(l.text())),
                body: String::from(body.text()),
            },
            RenderBlock::Quote(q) => Block::Quote(String::from(q.text())),
            RenderBlock::Table { headers, rows } => Block::Table {
                headers: headers
                    .into_iter()
                    .map(|c| String::from(c.text()))
                    .collect(),
                rows: rows
                    .into_iter()
                    .map(|row| row.into_iter().map(|c| String::from(c.text())).collect())
                    .collect(),
            },
            RenderBlock::Rule => Block::Rule,
            RenderBlock::Paragraph(p) => Block::Paragraph(String::from(p.text())),
        })
        .collect()
}

const fn op_tag2(b: [u8; 2]) -> u16 {
    u16::from_le_bytes([b[0] | 0x20, b[1] | 0x20])
}

const fn op_tag3(b: [u8; 3]) -> u32 {
    (b[0] as u32 | 0x20) | ((b[1] as u32 | 0x20) << 8) | ((b[2] as u32 | 0x20) << 16)
}

const fn op_tag4(b: [u8; 4]) -> u32 {
    u32::from_le_bytes([b[0] | 0x20, b[1] | 0x20, b[2] | 0x20, b[3] | 0x20])
}

const OP_JE: u16 = op_tag2(*b"je");
const OP_JG: u16 = op_tag2(*b"jg");
const OP_JL: u16 = op_tag2(*b"jl");
const OP_OR: u16 = op_tag2(*b"or");

const OP_MOV: u32 = op_tag3(*b"mov");
const OP_LEA: u32 = op_tag3(*b"lea");
const OP_ADD: u32 = op_tag3(*b"add");
const OP_SUB: u32 = op_tag3(*b"sub");
const OP_XOR: u32 = op_tag3(*b"xor");
const OP_AND: u32 = op_tag3(*b"and");
const OP_SHL: u32 = op_tag3(*b"shl");
const OP_SHR: u32 = op_tag3(*b"shr");
const OP_INC: u32 = op_tag3(*b"inc");
const OP_DEC: u32 = op_tag3(*b"dec");
const OP_CMP: u32 = op_tag3(*b"cmp");
const OP_NOP: u32 = op_tag3(*b"nop");
const OP_POP: u32 = op_tag3(*b"pop");
const OP_RET: u32 = op_tag3(*b"ret");
const OP_JMP: u32 = op_tag3(*b"jmp");
const OP_JNE: u32 = op_tag3(*b"jne");
const OP_JGE: u32 = op_tag3(*b"jge");
const OP_JLE: u32 = op_tag3(*b"jle");

const OP_IMUL: u32 = op_tag4(*b"imul");
const OP_TEST: u32 = op_tag4(*b"test");
const OP_PUSH: u32 = op_tag4(*b"push");
const OP_CALL: u32 = op_tag4(*b"call");

fn asm_first_token_bytes(t: &str) -> &[u8] {
    let tb = t.as_bytes();
    let check = tb.len().min(6);
    let mut i = 0;
    while i < check {
        let b = tb[i];
        if b >= 0x80 {
            return t.split_whitespace().next().unwrap_or("").as_bytes();
        }
        if b.is_ascii_whitespace() {
            return &tb[..i];
        }
        i += 1;
    }
    &tb[..check]
}

/// Color of one line of source code.
#[inline]
pub fn code_color(line: &str, is_asm: bool) -> Color {
    let p = palette();
    let t = line.trim_start();
    let tb = t.as_bytes();
    match tb.first().copied() {
        Some(b'/') if tb.get(1) == Some(&b'/') => return p.label_secondary,
        Some(b';') if is_asm => return p.label_secondary,
        Some(b'#') => return p.label_secondary,
        None => return p.label,
        _ => {}
    }
    if is_asm {
        if tb.last() == Some(&b':') {
            return p.orange;
        }
        let op = asm_first_token_bytes(t);
        return match op.len() {
            2 => match op_tag2([op[0], op[1]]) {
                OP_JE | OP_JG | OP_JL => p.pink,
                OP_OR => p.teal,
                _ => p.label,
            },
            3 => match op_tag3([op[0], op[1], op[2]]) {
                OP_MOV | OP_LEA | OP_ADD | OP_SUB | OP_XOR | OP_AND | OP_SHL | OP_SHR | OP_INC
                | OP_DEC | OP_CMP | OP_NOP | OP_POP => p.teal,
                OP_RET | OP_JMP | OP_JNE | OP_JGE | OP_JLE => p.pink,
                _ => p.label,
            },
            4 => match op_tag4([op[0], op[1], op[2], op[3]]) {
                OP_IMUL | OP_TEST | OP_PUSH => p.teal,
                OP_CALL => p.pink,
                _ => p.label,
            },
            5 if op.eq_ignore_ascii_case(b"pause") => p.teal,
            _ => p.label,
        };
    }
    let first_len = tb
        .iter()
        .position(|&b| !b.is_ascii_alphanumeric() && b != b'_')
        .unwrap_or(tb.len());
    let first = &tb[..first_len];
    let matched = match first_len {
        2 => match first {
            b"fn" => Some(p.pink),
            b"if" => Some(p.teal),
            _ => None,
        },
        3 => match first {
            b"pub" | b"use" | b"mod" | b"def" => Some(p.pink),
            b"let" | b"mut" | b"var" | b"for" => Some(p.teal),
            _ => None,
        },
        4 => match first {
            b"enum" | b"impl" | b"type" => Some(p.pink),
            b"else" | b"loop" => Some(p.teal),
            _ => None,
        },
        5 => match first {
            b"trait" | b"const" | b"async" | b"class" => Some(p.pink),
            b"while" | b"match" | b"break" => Some(p.teal),
            _ => None,
        },
        6 => match first {
            b"struct" | b"static" | b"unsafe" => Some(p.pink),
            b"return" => Some(p.teal),
            _ => None,
        },
        8 => match first {
            b"function" => Some(p.pink),
            b"continue" => Some(p.teal),
            _ => None,
        },
        _ => None,
    };
    if let Some(color) = matched {
        return color;
    }
    if tb.contains(&b'"') {
        p.orange
    } else {
        p.label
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

struct DocumentCache {
    source: String,
    label_color: Color,
    base_bits: u32,
    blocks: Rc<[RenderBlock]>,
}

/// Document in the type size `base`.
#[composable(no_skip)]
pub fn Document(source: String, base: f32, actions: CodeActions) {
    let label_color = palette().label;
    let base_bits = base.to_bits();
    let cache = remember(|| RefCell::new(Option::<DocumentCache>::None));
    let blocks = cache.with(|cell| {
        let mut slot = cell.borrow_mut();
        match slot.as_mut() {
            Some(cached)
                if cached.source == source
                    && cached.label_color == label_color
                    && cached.base_bits == base_bits =>
            {
                Rc::clone(&cached.blocks)
            }
            Some(cached) => {
                cached.source.clear();
                cached.source.push_str(&source);
                cached.label_color = label_color;
                cached.base_bits = base_bits;
                cached.blocks = Rc::from(parse_markdown_render(&source, label_color, base));
                Rc::clone(&cached.blocks)
            }
            None => {
                let parsed: Rc<[RenderBlock]> =
                    Rc::from(parse_markdown_render(&source, label_color, base));
                *slot = Some(DocumentCache {
                    source,
                    label_color,
                    base_bits,
                    blocks: Rc::clone(&parsed),
                });
                parsed
            }
        }
    });
    Column(
        Modifier::empty().fill_max_width(),
        ColumnSpec::default().vertical_arrangement(LinearArrangement::spaced_by(space::S)),
        move || {
            for index in 0..blocks.len() {
                draw(&blocks, index, base, &actions);
            }
        },
    );
}

fn draw(blocks: &Rc<[RenderBlock]>, index: usize, base: f32, actions: &CodeActions) {
    let p = palette();
    match &blocks[index] {
        RenderBlock::Heading { level, text: title } => {
            let size = match level {
                1 => base + 7.0,
                2 => base + 4.0,
                _ => base + 1.0,
            };
            let above = if *level == 1 { space::S } else { space::XS };
            Text(
                title.clone(),
                Modifier::empty().padding_each(0.0, above, 0.0, 0.0),
                strong(p.label, size),
            );
        }
        RenderBlock::Code { .. } => code_card(Rc::clone(blocks), index, base, actions),
        RenderBlock::Bullet { .. } => {
            let blocks = Rc::clone(blocks);
            Row(
                Modifier::empty()
                    .fill_max_width()
                    .padding_each(space::XS, 0.0, 0.0, 0.0),
                RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
                move || {
                    let RenderBlock::Bullet {
                        marker_text,
                        rendered,
                        ..
                    } = &blocks[index]
                    else {
                        return;
                    };
                    Text(
                        marker_text.clone(),
                        Modifier::empty(),
                        text(p.label_secondary, base),
                    );
                    Text(
                        rendered.clone(),
                        Modifier::empty().weight(1.0),
                        text(p.label, base),
                    );
                },
            );
        }
        RenderBlock::Quote(quote) => {
            let quote = quote.clone();
            // The line at the left has the height of the quote.
            let line = Modifier::empty()
                .fill_max_width()
                .draw_behind(move |scope| {
                    let height = scope.size().height;
                    let bar = Rect {
                        x: 0.0,
                        y: 0.0,
                        width: 3.0,
                        height,
                    };
                    scope.draw_round_rect_at(
                        bar,
                        Brush::solid(p.label_tertiary),
                        CornerRadii::uniform(1.5),
                    );
                });
            Text(
                quote,
                line.padding_each(space::M, 0.0, 0.0, 0.0),
                text(p.label_secondary, base),
            );
        }
        RenderBlock::Table { .. } => table(Rc::clone(blocks), index, base),
        RenderBlock::Rule => Separator(0.0),
        RenderBlock::Paragraph(paragraph) => {
            Text(paragraph.clone(), Modifier::empty(), text(p.label, base));
        }
    }
}

fn code_card(blocks: Rc<[RenderBlock]>, index: usize, base: f32, actions: &CodeActions) {
    let p = palette();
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
            let (header_blocks, actions) = (Rc::clone(&blocks), actions.clone());
            Row(
                Modifier::empty().fill_max_width(),
                RowSpec::default()
                    .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
                    .vertical_alignment(VerticalAlignment::CenterVertically),
                move || {
                    let RenderBlock::Code {
                        lang_label,
                        runnable,
                        snippet,
                        ..
                    } = &header_blocks[index]
                    else {
                        return;
                    };
                    Text(
                        lang_label.clone(),
                        Modifier::empty().weight(1.0),
                        text(p.label_secondary, size::SMALL),
                    );
                    if *runnable {
                        let (run, code) = (Rc::clone(&actions.run), Rc::clone(snippet));
                        PushButtonStr("code:run", "Run", ButtonKind::Normal, true, move || {
                            run(&code)
                        });
                    }
                    let (open, code) = (Rc::clone(&actions.open), Rc::clone(snippet));
                    PushButtonStr(
                        "code:open",
                        "Open in Editor",
                        ButtonKind::Normal,
                        true,
                        move || open(&code),
                    );
                },
            );
            let lines_blocks = Rc::clone(&blocks);
            Column(
                Modifier::empty().fill_max_width(),
                ColumnSpec::default(),
                move || {
                    let RenderBlock::Code { snippet, lines, .. } = &lines_blocks[index] else {
                        return;
                    };
                    let is_asm = snippet.is_asm;
                    for line in lines.iter() {
                        if line.text().is_empty() {
                            Text(
                                " ",
                                Modifier::empty(),
                                code(code_color("", is_asm), base - 1.0),
                            );
                        } else {
                            Text(
                                line.clone(),
                                Modifier::empty(),
                                code(code_color(line.text(), is_asm), base - 1.0),
                            );
                        }
                    }
                },
            );
        },
    );
}

fn table(blocks: Rc<[RenderBlock]>, index: usize, base: f32) {
    let p = palette();
    Column(
        Modifier::empty()
            .fill_max_width()
            .background(p.group)
            .rounded_corners(radius::ROW)
            .border(1.0, p.separator, RoundedCornerShape::uniform(radius::ROW)),
        ColumnSpec::default(),
        move || {
            let RenderBlock::Table { rows, .. } = &blocks[index] else {
                return;
            };
            table_row(Rc::clone(&blocks), index, None, strong(p.label, base - 1.0));
            for row_idx in 0..rows.len() {
                Separator(0.0);
                table_row(
                    Rc::clone(&blocks),
                    index,
                    Some(row_idx),
                    text(p.label, base - 1.0),
                );
            }
        },
    );
}

fn table_row(
    blocks: Rc<[RenderBlock]>,
    block_index: usize,
    row_index: Option<usize>,
    style: TextStyle,
) {
    Row(
        Modifier::empty()
            .fill_max_width()
            .padding_symmetric(space::M, 6.0),
        RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::M)),
        move || {
            let RenderBlock::Table { headers, rows } = &blocks[block_index] else {
                return;
            };
            let cells = match row_index {
                None => headers.as_slice(),
                Some(r) => rows[r].as_slice(),
            };
            for cell in cells {
                Text(cell.clone(), Modifier::empty().weight(1.0), style.clone());
            }
        },
    );
}

#[cfg(test)]
#[path = "tests/document_tests.rs"]
mod tests;
