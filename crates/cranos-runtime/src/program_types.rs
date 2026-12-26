//! What the programs of the installed images can open. The data comes from the desktop entries of
//! their packages: `apps/<program>.open` in an image holds one MIME type in each line.
//!
//! An image from an older builder has no such data. The intent router then uses the program name.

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

    /// Returns `true` for a program that shows web pages.
    pub fn is_browser(&self) -> bool {
        self.has(MediaType::WebLink.mime())
    }

    fn has(&self, name: &str) -> bool {
        matches!(self, Self::Types(types) if types.iter().any(|t| t == name))
    }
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
        None => {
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
