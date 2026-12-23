//! What the programs of the installed images can open. The data comes from the desktop entries of
//! their packages: `apps/<program>.open` in an image holds one MIME type in each line.
//!
//! An image from an older builder has no such data. The intent router then uses the program name.

use alloc::{format, string::String, vec::Vec};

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

fn parse_types(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in text.lines().map(str::trim) {
        let valid = line.len() <= MAX_TYPE_LEN
            && line.split('/').count() == 2
            && line.split('/').all(|part| !part.is_empty())
            && line
                .bytes()
                .all(|b| b.is_ascii_lowercase() || b.is_ascii_digit() || b"!#$&^_.+-/".contains(&b));
        if valid && !out.iter().any(|t| t == line) {
            out.push(String::from(line));
            if out.len() == MAX_TYPES {
                break;
            }
        }
    }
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

/// Tells why a program that already runs cannot take one more file now.
pub fn cannot_open_while_running(label: &str, opens: Option<&Opens>) -> String {
    match opens {
        Some(Opens::Types(_)) => format!("{label} still starts. Try again in a few seconds."),
        Some(Opens::Nothing) => format!("{label} opens nothing new while it runs. Close {label} first."),
        None => format!(
            "{label} already runs. Its package is too old to open one more item. Close {label} first, \
             or update it in the App Installer."
        ),
    }
}

/// The names in the packages of Linux programs for a type that CranOS calls by one name.
fn other_names(media: MediaType) -> &'static [&'static str] {
    match media {
        MediaType::SourceCode | MediaType::Markdown => &[
            "text/plain", "text/x-markdown", "text/x-csrc", "text/x-c++src", "text/x-python",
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
        MediaType::AudioOgg => &["application/ogg", "audio/x-vorbis+ogg", "audio/x-opus+ogg", "audio/opus"],
        MediaType::AudioAac => &["audio/mp4", "audio/x-m4a", "audio/x-aac", "audio/m4a"],
        MediaType::Pdf => &["application/x-pdf"],
        MediaType::ElfBinary => &["application/x-executable"],
        MediaType::DiskImage => &["application/x-cd-image", "application/x-raw-disk-image", "application/vnd.efi.iso"],
        MediaType::TextDocument => &[
            "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            "application/msword", "application/rtf", "text/rtf",
        ],
        MediaType::Spreadsheet => &[
            "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet", "application/vnd.ms-excel",
        ],
        MediaType::Presentation => &[
            "application/vnd.openxmlformats-officedocument.presentationml.presentation",
            "application/vnd.ms-powerpoint",
        ],
        MediaType::Archive => &[
            "application/x-tar", "application/x-compressed-tar", "application/gzip", "application/x-xz-compressed-tar",
            "application/x-zstd-compressed-tar", "application/x-7z-compressed", "application/vnd.rar",
        ],
        MediaType::WebLink => &["x-scheme-handler/http"],
        _ => &[],
    }
}
