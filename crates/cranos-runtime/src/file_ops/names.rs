//! Names of files.

use alloc::{format, string::String};

use crate::text_edit::TextEdit;

/// Name of a folder before the person gives it one.
pub const NEW_FOLDER: &str = "untitled folder";
/// Longest name of a Linux file system, in bytes.
const MAX_NAME_BYTES: usize = 255;
/// Last number that a search for a free name tries.
pub const MAX_NUMBER: u32 = 9999;

/// Checks a name that a person typed and returns it without the space around it. `windows` is true
/// for a volume that Windows reads too. Linux can write names there that Windows cannot open.
pub fn check(name: &str, windows: bool) -> Result<&str, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err("Type a name".into());
    }
    if name == "." || name == ".." {
        return Err(format!("{name} is no name for a file"));
    }
    if name.len() > MAX_NAME_BYTES {
        return Err("The name is too long".into());
    }
    let bad = |c: char| c.is_control() || "/\\".contains(c) || (windows && "<>:\"|?*".contains(c));
    if let Some(c) = name.chars().find(|c| bad(*c)) {
        return Err(if c.is_control() { "The name has a character without a sign".into() } else { format!("A name on this disk cannot have {c}") });
    }
    if windows && name.ends_with('.') {
        return Err("A name on this disk cannot end with a dot".into());
    }
    if windows && is_device(name) {
        return Err(format!("Windows keeps the name {name} for itself"));
    }
    Ok(name)
}

/// Names of Windows devices. An extension does not free them.
fn is_device(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim_end();
    if ["CON", "PRN", "AUX", "NUL"].iter().any(|device| stem.eq_ignore_ascii_case(device)) {
        return true;
    }
    let numbered = |device: &str| {
        stem.get(..3).is_some_and(|start| start.eq_ignore_ascii_case(device))
            && matches!(stem.as_bytes().get(3..), Some([b'1'..=b'9']))
    };
    numbered("COM") || numbered("LPT")
}

/// Splits a name before its extension. A name that starts with a dot has no other extension there.
pub fn split(name: &str) -> (&str, &str) {
    match name.rfind('.') {
        Some(at) if at > 0 && at + 1 < name.len() && !name[at..].contains(' ') => name.split_at(at),
        _ => (name, ""),
    }
}

/// Selects the part that the first letter of a new name replaces. This is the name without its
/// extension. A folder has no extension.
pub fn selected(name: &str, is_dir: bool) -> TextEdit {
    let stem = if is_dir { name } else { split(name).0 };
    TextEdit::selecting(name, 0..stem.len())
}

/// `report.pdf` with the number 2 is `report 2.pdf`. The number 1 keeps the name.
pub fn numbered(name: &str, number: u32) -> String {
    if number <= 1 {
        return name.into();
    }
    let (stem, extension) = split(name);
    let tail = format!(" {number}{extension}");
    format!("{}{tail}", shorten(stem, MAX_NAME_BYTES.saturating_sub(tail.len())))
}

/// Start of a text with at most `bytes` bytes.
pub fn shorten(text: &str, bytes: usize) -> &str {
    let mut end = text.len().min(bytes);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}
