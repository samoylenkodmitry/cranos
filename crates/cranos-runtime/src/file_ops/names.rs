//! Names of files.

use alloc::string::String;

use crate::text_edit::TextEdit;

/// Name of a folder before the person gives it one.
pub const NEW_FOLDER: &str = "untitled folder";
// Longest name of a Linux file system, in bytes.
const MAX_NAME_BYTES: usize = 255;
/// Last number that a search for a free name tries.
pub const MAX_NUMBER: u32 = 9999;

#[inline]
fn format_u32_dec(mut n: u32, buf: &mut [u8; 10]) -> &str {
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    core::str::from_utf8(&buf[i..]).unwrap_or("0")
}

/// Checks a name that a person typed and returns it without the space around it. `windows` is true
/// for a volume that Windows reads too. Linux can write names there that Windows cannot open.
pub fn check(name: &str, windows: bool) -> Result<&str, String> {
    let name = name.trim();
    if name.is_empty() {
        return Err(String::from("Type a name"));
    }
    if name == "." || name == ".." {
        let mut msg = String::with_capacity(name.len() + 22);
        msg.push_str(name);
        msg.push_str(" is no name for a file");
        return Err(msg);
    }
    if name.len() > MAX_NAME_BYTES {
        return Err(String::from("The name is too long"));
    }
    let bad = |c: char| c.is_control() || "/\\".contains(c) || (windows && "<>:\"|?*".contains(c));
    if let Some(c) = name.chars().find(|c| bad(*c)) {
        return Err(if c.is_control() {
            String::from("The name has a character without a sign")
        } else {
            let mut msg = String::with_capacity(32 + c.len_utf8());
            msg.push_str("A name on this disk cannot have ");
            msg.push(c);
            msg
        });
    }
    if windows && name.ends_with('.') {
        return Err(String::from("A name on this disk cannot end with a dot"));
    }
    if windows && is_device(name) {
        let mut msg = String::with_capacity(34 + name.len());
        msg.push_str("Windows keeps the name ");
        msg.push_str(name);
        msg.push_str(" for itself");
        return Err(msg);
    }
    Ok(name)
}

// Names of Windows devices. An extension does not free them.
fn is_device(name: &str) -> bool {
    let stem = name.split('.').next().unwrap_or(name).trim_end();
    if ["CON", "PRN", "AUX", "NUL"]
        .iter()
        .any(|device| stem.eq_ignore_ascii_case(device))
    {
        return true;
    }
    let numbered = |device: &str| {
        stem.get(..3)
            .is_some_and(|start| start.eq_ignore_ascii_case(device))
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

/// Appends the numbered form of `name` directly into `out` without clearing existing content
/// or allocating when `out` has capacity (`report.pdf` + `2` -> `report 2.pdf`; `<= 1` keeps `name`).
pub fn append_numbered_into(name: &str, number: u32, out: &mut String) {
    if number <= 1 {
        out.push_str(name);
        return;
    }
    let (stem, extension) = split(name);
    let mut digits_buf = [0u8; 10];
    let digits = format_u32_dec(number, &mut digits_buf);
    let tail_len = 1 + digits.len() + extension.len();
    let kept_stem = shorten(stem, MAX_NAME_BYTES.saturating_sub(tail_len));
    out.reserve(kept_stem.len() + tail_len);
    out.push_str(kept_stem);
    out.push(' ');
    out.push_str(digits);
    out.push_str(extension);
}

/// Writes the numbered form of `name` into reusable buffer `out` (clearing `out` first).
pub fn numbered_into(name: &str, number: u32, out: &mut String) {
    out.clear();
    append_numbered_into(name, number, out);
}

/// `report.pdf` with the number 2 is `report 2.pdf`. The number 1 keeps the name.
pub fn numbered(name: &str, number: u32) -> String {
    if number <= 1 {
        return String::from(name);
    }
    let mut out = String::new();
    append_numbered_into(name, number, &mut out);
    out
}

/// Start of a text with at most `bytes` bytes.
pub fn shorten(text: &str, bytes: usize) -> &str {
    let mut end = text.len().min(bytes);
    while !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}
