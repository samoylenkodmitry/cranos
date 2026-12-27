//! What the programs of the installed images can open. The data comes from the desktop entries of
//! their packages: `apps/<program>.open` in an image holds one MIME type in each line.
//!
//! An image from an older builder has no such data. CranOS then reads the desktop entries inside the image
//! and takes the one that starts the same command, see [`listed_by_entries`].

use alloc::string::String;
use alloc::vec::Vec;

use crate::intent::MediaType;
use crate::linux_app::Entry;

/// The largest `apps/<program>.open` file. The kernel reads no more.
pub const MAX_TYPES_BYTES: usize = 64 * 1024;
const MAX_TYPES: usize = 512;
const MAX_TYPE_LEN: usize = 127;

/// What one program can open.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ProgramTypes {
    pub image: String,
    pub program: String,
    pub opens: Opens,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Opens {
    /// The package names no place for a file in its command.
    Nothing,
    /// The program takes a file. An empty list means that the package names no types.
    Types(Vec<String>),
    /// The types of a program in an image from an older builder. It takes a file only at its start.
    Listed(Vec<String>),
}

impl ProgramTypes {
    pub fn new(image: &str, program: &str, text: Option<&str>) -> Self {
        Self {
            image: String::from(image),
            program: String::from(program),
            opens: text.map_or(Opens::Nothing, |text| Opens::Types(parse_types(text))),
        }
    }
}

/// Returns the data of the program of `entry`, or `None` for an image without data.
pub fn opens_of<'a>(programs: &'a [ProgramTypes], entry: &Entry) -> Option<&'a Opens> {
    programs
        .iter()
        .find(|p| p.image == entry.image() && p.program == entry.program())
        .map(|p| &p.opens)
}

#[inline]
const fn is_mime_char(b: u8) -> bool {
    matches!(
        b,
        b'a'..=b'z'
            | b'0'..=b'9'
            | b'!'
            | b'#'
            | b'$'
            | b'&'
            | b'^'
            | b'_'
            | b'.'
            | b'+'
            | b'-'
            | b'/'
    )
}

#[inline]
fn is_valid_mime_type(line: &str) -> bool {
    let bytes = line.as_bytes();
    if bytes.is_empty() || bytes.len() > MAX_TYPE_LEN {
        return false;
    }
    let mut slash_pos = None;
    for (idx, &b) in bytes.iter().enumerate() {
        if !is_mime_char(b) {
            return false;
        }
        if b == b'/' {
            if slash_pos.is_some() {
                return false;
            }
            slash_pos = Some(idx);
        }
    }
    matches!(slash_pos, Some(pos) if pos > 0 && pos + 1 < bytes.len())
}

/// Parses `apps/<program>.open` MIME type lines directly into `out`, reusing existing `Vec` and
/// `String` capacities on repeated reloads.
pub fn parse_types_into(text: &str, out: &mut Vec<String>) {
    let mut written = 0usize;
    for line in text.lines().map(str::trim) {
        if is_valid_mime_type(line) && !out[..written].iter().any(|t| t == line) {
            if written < out.len() {
                out[written].clear();
                out[written].push_str(line);
            } else {
                out.push(String::from(line));
            }
            written += 1;
            if written == MAX_TYPES {
                break;
            }
        }
    }
    out.truncate(written);
}

fn parse_types(text: &str) -> Vec<String> {
    let hint = (text.as_bytes().iter().filter(|&&b| b == b'\n').count() + 1).min(MAX_TYPES);
    let mut out = Vec::with_capacity(hint.min(32));
    parse_types_into(text, &mut out);
    out
}

impl Opens {
    /// Returns `true` when the package lists `media` or one of its other names.
    pub fn lists(&self, media: MediaType) -> bool {
        self.has(media.mime()) || other_names(media).iter().any(|name| self.has(name))
    }

    /// Returns `true` when the image comes from a builder that tells what its programs open. Such a program takes
    /// links, and it can take a file while it runs.
    pub fn is_told(&self) -> bool {
        !matches!(self, Self::Listed(_))
    }

    /// Returns `true` for a program that shows web pages.
    pub fn is_browser(&self) -> bool {
        self.has(MediaType::WebLink.mime())
    }

    fn has(&self, name: &str) -> bool {
        matches!(self, Self::Types(types) | Self::Listed(types) if types.iter().any(|t| t == name))
    }
}

/// The largest desktop entry and the largest start script. The kernel reads no more.
pub const MAX_ENTRY_BYTES: usize = 64 * 1024;
/// The most desktop entries of one image.
pub const MAX_ENTRIES: usize = 256;

/// Finds the types of a program in an image from an older builder. `script` starts the program and `entries` are
/// the desktop entries of the image. Returns `None` when no entry starts the command of the script.
pub fn listed_by_entries(script: &str, entries: &[String]) -> Option<Opens> {
    let script: Vec<String> = script
        .lines()
        .filter(|line| !line.trim_start().starts_with('#'))
        .flat_map(words)
        .collect();
    let entries: Vec<(Vec<String>, &str)> = entries.iter().filter_map(|text| command_of(text)).collect();
    // A script can start a terminal with the program behind it, and both can have an entry. The program comes last.
    let (_, _, program) = entries
        .iter()
        .filter_map(|(command, _)| {
            let at = script
                .windows(command.len())
                .rposition(|part| starts_same(part, command))?;
            Some((at, command.len(), file_name(&command[0])))
        })
        .max_by_key(|&(at, len, _)| (at, len))?;
    // A package can have one entry for each kind of document, all with the same program.
    let mut text = String::new();
    for (_, types) in entries.iter().filter(|(command, _)| file_name(&command[0]) == program) {
        for one in types.split(';') {
            text.push_str(&one.trim().to_ascii_lowercase());
            text.push('\n');
        }
    }
    Some(Opens::Listed(parse_types(&text)))
}

fn starts_same(part: &[String], command: &[String]) -> bool {
    file_name(&part[0]) == file_name(&command[0]) && part[1..] == command[1..]
}

fn file_name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}

// The words of `Exec=` without the places for files, and the value of `MimeType=`.
fn command_of(entry: &str) -> Option<(Vec<String>, &str)> {
    let (mut exec, mut types, mut inside) = (None, "", false);
    for line in entry.lines().map(str::trim) {
        if line.starts_with('[') {
            if inside {
                break;
            }
            inside = line == "[Desktop Entry]";
        } else if let Some((key, value)) = line.split_once('=').filter(|_| inside) {
            match key.trim_end() {
                "Exec" => exec = exec.or(Some(value.trim())),
                "MimeType" if types.is_empty() => types = value.trim(),
                _ => {}
            }
        }
    }
    let mut command: Vec<String> = words(exec?)
        .into_iter()
        .map(|word| without_places(&word))
        .filter(|word| !word.is_empty())
        .collect();
    let settings = command
        .iter()
        .take_while(|word| *word == "env" || word.contains('='))
        .count();
    command.drain(..settings);
    (!command.is_empty()).then_some((command, types))
}

// `%f` and the other codes hold the place of a file. `%%` is one sign.
fn without_places(word: &str) -> String {
    let (mut out, mut letters) = (String::new(), word.chars());
    while let Some(letter) = letters.next() {
        if letter != '%' || letters.next() == Some('%') {
            out.push(letter);
        }
    }
    out
}

// The words of a line for a shell. A quote keeps its text in one word.
fn words(line: &str) -> Vec<String> {
    let (mut all, mut word, mut quote, mut letters) = (Vec::new(), None::<String>, None, line.chars());
    while let Some(letter) = letters.next() {
        match (quote, letter) {
            (Some(open), _) if letter == open => quote = None,
            (None, '"' | '\'') => {
                quote = Some(letter);
                word.get_or_insert_default();
            }
            (None | Some('"'), '\\') => {
                if let Some(next) = letters.next() {
                    word.get_or_insert_default().push(next);
                }
            }
            (None, _) if letter.is_whitespace() || matches!(letter, ';' | '&' | '|' | '(' | ')') => {
                all.extend(word.take());
            }
            _ => word.get_or_insert_default().push(letter),
        }
    }
    all.extend(word);
    all
}

/// Writes why a program that already runs cannot take one more file into `out` without extra
/// temporary formatting allocations.
pub fn cannot_open_while_running_into(label: &str, opens: Option<&Opens>, out: &mut String) {
    out.clear();
    out.push_str(label);
    match opens {
        Some(Opens::Types(_)) => out.push_str(" still starts. Try again in a few seconds."),
        Some(Opens::Nothing) => {
            out.push_str(" opens nothing new while it runs. Close ");
            out.push_str(label);
            out.push_str(" first.");
        }
        None | Some(Opens::Listed(_)) => {
            out.push_str(" already runs. Its package is too old to open one more item. Close ");
            out.push_str(label);
            out.push_str(" first, or update it in the App Installer.");
        }
    }
}

/// Tells why a program that already runs cannot take one more file now.
pub fn cannot_open_while_running(label: &str, opens: Option<&Opens>) -> String {
    let mut out = String::with_capacity(label.len() * 2 + 88);
    cannot_open_while_running_into(label, opens, &mut out);
    out
}

// The names in the packages of Linux programs for a type that CranOS calls by one name.
fn other_names(media: MediaType) -> &'static [&'static str] {
    match media {
        MediaType::SourceCode | MediaType::Markdown => &[
            "text/plain",
            "text/x-markdown",
            "text/x-csrc",
            "text/x-c++src",
            "text/x-python",
            "application/x-shellscript",
        ],
        MediaType::Html => &["application/xhtml+xml"],
        MediaType::KiwixZim => &["application/x-openzim"],
        MediaType::ImageJpeg => &["image/jpg", "image/pjpeg"],
        MediaType::ImageBmp => &["image/x-bmp", "image/x-ms-bmp"],
        MediaType::ImageSvg => &["image/svg", "image/svg+xml-compressed"],
        MediaType::VideoMp4 => &["video/x-m4v", "video/quicktime", "application/mp4"],
        MediaType::VideoMkv => &["video/matroska"],
        MediaType::VideoAvi => &["video/avi", "video/vnd.avi", "video/msvideo"],
        MediaType::AudioFlac => &["audio/x-flac"],
        MediaType::AudioMp3 => &["audio/mp3", "audio/x-mp3", "audio/x-mpeg"],
        MediaType::AudioWav => &["audio/x-wav", "audio/vnd.wave", "audio/wave"],
        MediaType::AudioOgg => &[
            "application/ogg",
            "audio/x-vorbis+ogg",
            "audio/x-opus+ogg",
            "audio/opus",
        ],
        MediaType::AudioAac => &["audio/mp4", "audio/x-m4a", "audio/x-aac", "audio/m4a"],
        MediaType::Pdf => &["application/x-pdf"],
        MediaType::ElfBinary => &["application/x-executable"],
        MediaType::DiskImage => &[
            "application/x-cd-image",
            "application/x-raw-disk-image",
            "application/vnd.efi.iso",
        ],
        MediaType::TextDocument => &[
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/msword",
            "application/rtf",
            "text/rtf",
        ],
        MediaType::Spreadsheet => &[
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            "application/vnd.ms-excel",
        ],
        MediaType::Presentation => &[
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "application/vnd.ms-powerpoint",
        ],
        MediaType::Archive => &[
            "application/x-tar",
            "application/x-compressed-tar",
            "application/gzip",
            "application/x-xz-compressed-tar",
            "application/x-zstd-compressed-tar",
            "application/x-7z-compressed",
            "application/vnd.rar",
        ],
        MediaType::WebLink => &["x-scheme-handler/http"],
        _ => &[],
    }
}
