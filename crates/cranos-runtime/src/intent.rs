#![forbid(unsafe_code)]
//! Typed MIME/media-type detection and intent routing between native CranOS apps
//! and isolated Linux containers.
//!
//! File handoff to Linux containers is strictly single-file capability-scoped:
//! the host validates and copies only the explicitly selected file into the
//! guest's temporary `CRWS0001` workspace (`open/<sanitized_name>`).

use alloc::{string::String, vec::Vec};

use crate::linux_app::Entry;
use crate::program_types::{Opens, ProgramTypes, opens_of};
use crate::system_config::{
    BuiltinBootApp, container_key_eq, valid_container_key, write_container_key,
};

/// Maximum single-file payload copied into a Linux container workspace for an open intent.
pub const MAX_INTENT_FILE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum persisted `intent.<mime>.<verb>=...` bindings in `SystemConfig`.
pub const MAX_INTENT_BINDINGS: usize = 64;
/// Maximum sanitized filename length placed under `open/<name>` in `CRWS0001`.
pub const MAX_OPEN_FILENAME_LEN: usize = 96;

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum MediaType {
    PlainText,
    SourceCode,
    Markdown,
    Html,
    KiwixZim,
    GgufModel,
    ImagePng,
    ImageJpeg,
    ImageBmp,
    ImageWebp,
    ImageGif,
    ImageSvg,
    VideoMp4,
    VideoMkv,
    VideoWebm,
    VideoAvi,
    AudioFlac,
    AudioMp3,
    AudioWav,
    AudioOgg,
    AudioAac,
    Pdf,
    /// A letter or another text of an office program.
    TextDocument,
    Spreadsheet,
    Presentation,
    Ebook,
    Archive,
    ElfBinary,
    DiskImage,
    Directory,
    Binary,
    /// An address of the web. No file has this type.
    WebLink,
    /// An address of a mail. No file has this type.
    MailLink,
}

impl MediaType {
    /// Detects the media type from file extension first, falling back to magic bytes
    /// when the extension is unknown or absent.
    pub fn detect(path: &str, magic: Option<&[u8]>) -> Self {
        if let Some(ext) = extension_slice(path) {
            let mut buf = [0u8; 16];
            let len = ext.len();
            for (dst, &src) in buf[..len].iter_mut().zip(ext.as_bytes()) {
                *dst = src.to_ascii_lowercase();
            }
            match &buf[..len] {
                b"txt" | b"log" | b"csv" | b"tsv" | b"ini" | b"conf" | b"cfg" | b"env" => {
                    return Self::PlainText;
                }
                b"rs" | b"c" | b"h" | b"cc" | b"cpp" | b"hpp" | b"py" | b"sh" | b"bash"
                | b"toml" | b"json" | b"yaml" | b"yml" | b"xml" | b"wgsl" | b"glsl" | b"asm"
                | b"s" | b"ld" | b"cranscript" | b"js" | b"ts" | b"css" | b"sql" => {
                    return Self::SourceCode;
                }
                b"md" | b"markdown" => return Self::Markdown,
                b"html" | b"htm" | b"xhtml" => return Self::Html,
                b"zim" => return Self::KiwixZim,
                b"gguf" => return Self::GgufModel,
                b"png" => return Self::ImagePng,
                b"jpg" | b"jpeg" => return Self::ImageJpeg,
                b"bmp" => return Self::ImageBmp,
                b"webp" => return Self::ImageWebp,
                b"gif" => return Self::ImageGif,
                b"svg" => return Self::ImageSvg,
                b"mp4" | b"m4v" | b"mov" => return Self::VideoMp4,
                b"mkv" => return Self::VideoMkv,
                b"webm" => return Self::VideoWebm,
                b"avi" => return Self::VideoAvi,
                b"flac" => return Self::AudioFlac,
                b"mp3" => return Self::AudioMp3,
                b"wav" => return Self::AudioWav,
                b"ogg" | b"opus" => return Self::AudioOgg,
                b"m4a" | b"aac" => return Self::AudioAac,
                b"pdf" => return Self::Pdf,
                b"odt" | b"ott" | b"docx" | b"doc" | b"rtf" => return Self::TextDocument,
                b"ods" | b"xlsx" | b"xls" => return Self::Spreadsheet,
                b"odp" | b"pptx" | b"ppt" => return Self::Presentation,
                b"epub" => return Self::Ebook,
                b"zip" | b"tar" | b"gz" | b"tgz" | b"xz" | b"txz" | b"zst" | b"7z" | b"rar" => {
                    return Self::Archive;
                }
                b"elf" | b"efi" => return Self::ElfBinary,
                b"img" | b"iso" | b"raw" | b"qcow2" => return Self::DiskImage,
                _ => {}
            }
        }
        if let Some(bytes) = magic {
            if let Some(sniffed) = Self::sniff_magic(bytes) {
                return sniffed;
            }
            if looks_like_utf8_text(bytes) {
                return Self::PlainText;
            }
        }
        Self::Binary
    }

    /// Sniffs well-known container/file signatures from the leading bytes.
    pub fn sniff_magic(bytes: &[u8]) -> Option<Self> {
        if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
            return Some(Self::ImagePng);
        }
        if bytes.starts_with(&[0xFF, 0xD8, 0xFF]) {
            return Some(Self::ImageJpeg);
        }
        if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
            return Some(Self::ImageWebp);
        }
        if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"WAVE" {
            return Some(Self::AudioWav);
        }
        if bytes.len() >= 12 && &bytes[0..4] == b"RIFF" && &bytes[8..12] == b"AVI " {
            return Some(Self::VideoAvi);
        }
        if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
            return Some(Self::ImageGif);
        }
        if bytes.starts_with(b"BM") && bytes.len() >= 26 {
            return Some(Self::ImageBmp);
        }
        if bytes.starts_with(b"ZIM\x04") {
            return Some(Self::KiwixZim);
        }
        if bytes.starts_with(b"GGUF") {
            return Some(Self::GgufModel);
        }
        if bytes.starts_with(b"\x7fELF") {
            return Some(Self::ElfBinary);
        }
        if bytes.starts_with(b"%PDF-") {
            return Some(Self::Pdf);
        }
        if bytes.starts_with(b"fLaC") {
            return Some(Self::AudioFlac);
        }
        if bytes.starts_with(b"OggS") {
            return Some(Self::AudioOgg);
        }
        if bytes.starts_with(b"ID3") {
            return Some(Self::AudioMp3);
        }
        if bytes.len() >= 12 && &bytes[4..8] == b"ftyp" {
            return Some(Self::VideoMp4);
        }
        if bytes.starts_with(&[0x1A, 0x45, 0xDF, 0xA3]) {
            return Some(Self::VideoMkv);
        }
        None
    }

    pub fn mime(self) -> &'static str {
        match self {
            Self::PlainText => "text/plain",
            Self::SourceCode => "text/x-source",
            Self::Markdown => "text/markdown",
            Self::Html => "text/html",
            Self::KiwixZim => "application/x-zim",
            Self::GgufModel => "application/x-gguf",
            Self::ImagePng => "image/png",
            Self::ImageJpeg => "image/jpeg",
            Self::ImageBmp => "image/bmp",
            Self::ImageWebp => "image/webp",
            Self::ImageGif => "image/gif",
            Self::ImageSvg => "image/svg+xml",
            Self::VideoMp4 => "video/mp4",
            Self::VideoMkv => "video/x-matroska",
            Self::VideoWebm => "video/webm",
            Self::VideoAvi => "video/x-msvideo",
            Self::AudioFlac => "audio/flac",
            Self::AudioMp3 => "audio/mpeg",
            Self::AudioWav => "audio/wav",
            Self::AudioOgg => "audio/ogg",
            Self::AudioAac => "audio/aac",
            Self::Pdf => "application/pdf",
            Self::TextDocument => "application/vnd.oasis.opendocument.text",
            Self::Spreadsheet => "application/vnd.oasis.opendocument.spreadsheet",
            Self::Presentation => "application/vnd.oasis.opendocument.presentation",
            Self::Ebook => "application/epub+zip",
            Self::Archive => "application/zip",
            Self::WebLink => "x-scheme-handler/https",
            Self::MailLink => "x-scheme-handler/mailto",
            Self::ElfBinary => "application/x-elf",
            Self::DiskImage => "application/x-disk-image",
            Self::Directory => "inode/directory",
            Self::Binary => "application/octet-stream",
        }
    }

    pub fn parse_mime(s: &str) -> Option<Self> {
        match s {
            "text/plain" => Some(Self::PlainText),
            "text/x-source" => Some(Self::SourceCode),
            "text/markdown" => Some(Self::Markdown),
            "text/html" => Some(Self::Html),
            "application/x-zim" => Some(Self::KiwixZim),
            "application/x-gguf" => Some(Self::GgufModel),
            "image/png" => Some(Self::ImagePng),
            "image/jpeg" => Some(Self::ImageJpeg),
            "image/bmp" => Some(Self::ImageBmp),
            "image/webp" => Some(Self::ImageWebp),
            "image/gif" => Some(Self::ImageGif),
            "image/svg+xml" => Some(Self::ImageSvg),
            "video/mp4" => Some(Self::VideoMp4),
            "video/x-matroska" => Some(Self::VideoMkv),
            "video/webm" => Some(Self::VideoWebm),
            "video/x-msvideo" => Some(Self::VideoAvi),
            "audio/flac" => Some(Self::AudioFlac),
            "audio/mpeg" => Some(Self::AudioMp3),
            "audio/wav" => Some(Self::AudioWav),
            "audio/ogg" => Some(Self::AudioOgg),
            "audio/aac" => Some(Self::AudioAac),
            "application/pdf" => Some(Self::Pdf),
            "application/vnd.oasis.opendocument.text" => Some(Self::TextDocument),
            "application/vnd.oasis.opendocument.spreadsheet" => Some(Self::Spreadsheet),
            "application/vnd.oasis.opendocument.presentation" => Some(Self::Presentation),
            "application/epub+zip" => Some(Self::Ebook),
            "application/zip" => Some(Self::Archive),
            "x-scheme-handler/https" => Some(Self::WebLink),
            "x-scheme-handler/mailto" => Some(Self::MailLink),
            "application/x-elf" => Some(Self::ElfBinary),
            "application/x-disk-image" => Some(Self::DiskImage),
            "inode/directory" => Some(Self::Directory),
            "application/octet-stream" => Some(Self::Binary),
            _ => None,
        }
    }

    pub fn category(self) -> &'static str {
        match self {
            Self::PlainText | Self::Markdown => "Text",
            Self::SourceCode => "Code",
            Self::Html => "Web",
            Self::KiwixZim => "Knowledge",
            Self::GgufModel => "Model",
            Self::ImagePng
            | Self::ImageJpeg
            | Self::ImageBmp
            | Self::ImageWebp
            | Self::ImageGif
            | Self::ImageSvg => "Image",
            Self::VideoMp4 | Self::VideoMkv | Self::VideoWebm | Self::VideoAvi => "Video",
            Self::AudioFlac | Self::AudioMp3 | Self::AudioWav | Self::AudioOgg | Self::AudioAac => {
                "Audio"
            }
            Self::Pdf
            | Self::TextDocument
            | Self::Spreadsheet
            | Self::Presentation
            | Self::Ebook => "Document",
            Self::Archive => "Archive",
            Self::WebLink | Self::MailLink => "Link",
            Self::Directory => "Folder",
            Self::ElfBinary | Self::DiskImage | Self::Binary => "Binary",
        }
    }

    pub fn is_text_like(self) -> bool {
        matches!(
            self,
            Self::PlainText | Self::SourceCode | Self::Markdown | Self::Html
        )
    }

    pub fn is_link(self) -> bool {
        matches!(self, Self::WebLink | Self::MailLink)
    }

    pub fn is_document(self) -> bool {
        matches!(
            self,
            Self::Pdf | Self::TextDocument | Self::Spreadsheet | Self::Presentation | Self::Ebook
        )
    }

    /// Returns `true` for a file that people change in a program: text, office documents and images.
    /// A program gets every other file only for reading.
    pub fn is_editable(self) -> bool {
        self.is_text_like() || self.is_document() || self.is_image()
    }

    pub fn is_image(self) -> bool {
        matches!(
            self,
            Self::ImagePng
                | Self::ImageJpeg
                | Self::ImageBmp
                | Self::ImageWebp
                | Self::ImageGif
                | Self::ImageSvg
        )
    }

    pub fn is_audio(self) -> bool {
        matches!(
            self,
            Self::AudioFlac | Self::AudioMp3 | Self::AudioWav | Self::AudioOgg | Self::AudioAac
        )
    }

    pub fn is_video(self) -> bool {
        matches!(
            self,
            Self::VideoMp4 | Self::VideoMkv | Self::VideoWebm | Self::VideoAvi
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum IntentVerb {
    View,
    Edit,
    Play,
    LoadModel,
    AskAi,
}

impl IntentVerb {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::View => "view",
            Self::Edit => "edit",
            Self::Play => "play",
            Self::LoadModel => "load_model",
            Self::AskAi => "ask_ai",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "view" => Some(Self::View),
            "edit" => Some(Self::Edit),
            "play" => Some(Self::Play),
            "load_model" => Some(Self::LoadModel),
            "ask_ai" => Some(Self::AskAi),
            _ => None,
        }
    }

    pub fn default_for(media: MediaType) -> Self {
        match media {
            MediaType::GgufModel => Self::LoadModel,
            m if m.is_audio() || m.is_video() => Self::Play,
            _ => Self::View,
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum NativeHandler {
    FilesPreview,
    CodeEditor,
    KiwixReader,
    WebReader,
    ModelsLoader,
    AiChat,
}

impl NativeHandler {
    pub fn id(self) -> &'static str {
        match self {
            Self::FilesPreview => "files",
            Self::CodeEditor => "editor",
            Self::KiwixReader => "kiwix",
            Self::WebReader => "web",
            Self::ModelsLoader => "models",
            Self::AiChat => "chat",
        }
    }

    pub fn label(self) -> &'static str {
        match self {
            Self::FilesPreview => BuiltinBootApp::Files.name(),
            Self::CodeEditor => BuiltinBootApp::Editor.name(),
            Self::KiwixReader => BuiltinBootApp::Kiwix.name(),
            Self::WebReader => BuiltinBootApp::Web.name(),
            Self::ModelsLoader => BuiltinBootApp::Models.name(),
            Self::AiChat => BuiltinBootApp::Chat.name(),
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        match s {
            "files" => Some(Self::FilesPreview),
            "editor" => Some(Self::CodeEditor),
            "kiwix" => Some(Self::KiwixReader),
            "web" => Some(Self::WebReader),
            "models" => Some(Self::ModelsLoader),
            "chat" => Some(Self::AiChat),
            _ => None,
        }
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum IntentTarget {
    Native(NativeHandler),
    Container { key: String },
}

impl IntentTarget {
    /// Writes the encoded target string directly into `out` without allocating an intermediate `String`.
    pub fn write_encoded(&self, out: &mut impl core::fmt::Write) -> Result<(), &'static str> {
        match self {
            Self::Native(h) => {
                out.write_str("native:").map_err(|_| "format error")?;
                out.write_str(h.id()).map_err(|_| "format error")
            }
            Self::Container { key } => {
                if !valid_container_key(key) {
                    return Err("invalid intent container key");
                }
                out.write_str("container:").map_err(|_| "format error")?;
                out.write_str(key).map_err(|_| "format error")
            }
        }
    }

    pub fn encode(&self) -> Result<String, &'static str> {
        let cap = match self {
            Self::Native(h) => 7 + h.id().len(),
            Self::Container { key } => 10 + key.len(),
        };
        let mut out = String::with_capacity(cap);
        self.write_encoded(&mut out)?;
        Ok(out)
    }

    pub fn parse(s: &str) -> Result<Self, &'static str> {
        if let Some(id) = s.strip_prefix("native:") {
            let handler = NativeHandler::parse(id).ok_or("unknown native intent handler")?;
            return Ok(Self::Native(handler));
        }
        if let Some(key) = s.strip_prefix("container:") {
            if !valid_container_key(key) {
                return Err("invalid intent container key");
            }
            return Ok(Self::Container {
                key: String::from(key),
            });
        }
        Err("invalid intent target")
    }
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntentBinding {
    pub media: MediaType,
    pub verb: IntentVerb,
    pub target: IntentTarget,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntentCandidate {
    pub target: IntentTarget,
    pub label: String,
    pub detail: String,
    pub is_default: bool,
    pub is_user_override: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntentResolution {
    pub media: MediaType,
    pub verb: IntentVerb,
    pub default: IntentTarget,
    pub is_user_override: bool,
    pub candidates: Vec<IntentCandidate>,
}

/// Default target identified by [`resolve_default_media`] without allocating candidate strings.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolvedDefaultTarget {
    Native(NativeHandler),
    Container { catalog_index: usize },
}

/// Allocation-free result returned by [`resolve_default_intent_for_kind`] and [`resolve_default_media`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DefaultIntent {
    pub media: MediaType,
    pub verb: IntentVerb,
    pub target: ResolvedDefaultTarget,
    pub is_user_override: bool,
}

/// Reusable candidate buffer pool for zero-allocation calls to [`resolve_media_into`] and
/// [`resolve_intent_for_kind_into`].
#[derive(Clone, Debug, Default)]
pub struct IntentScratch {
    spare: Vec<IntentCandidate>,
    default_key_buf: String,
    scored_scratch: Vec<(u8, usize)>,
}

impl IntentScratch {
    /// Creates an empty candidate scratch pool.
    pub const fn new() -> Self {
        Self {
            spare: Vec::new(),
            default_key_buf: String::new(),
            scored_scratch: Vec::new(),
        }
    }
}

fn stash_default_key(target: &mut IntentTarget, buf: &mut String) {
    if let IntentTarget::Container { key } = target
        && key.capacity() > buf.capacity()
    {
        *buf = core::mem::take(key);
    }
}

fn assign_default_native(target: &mut IntentTarget, buf: &mut String, handler: NativeHandler) {
    stash_default_key(target, buf);
    *target = IntentTarget::Native(handler);
}

fn assign_default_container_key(target: &mut IntentTarget, buf: &mut String, new_key: &str) {
    match target {
        IntentTarget::Container { key } => assign_str_clear(key, new_key),
        _ => {
            let mut key = core::mem::take(buf);
            if key.capacity() < new_key.len() {
                key.reserve(new_key.len().max(64));
            }
            assign_str_clear(&mut key, new_key);
            *target = IntentTarget::Container { key };
        }
    }
}

fn assign_str_clear(dst: &mut String, s: &str) {
    dst.clear();
    dst.push_str(s);
}

fn recycle_native_candidate(
    spare: &mut Vec<IntentCandidate>,
    default_key_buf: &mut String,
    handler: NativeHandler,
    detail: &str,
) -> IntentCandidate {
    if let Some(pos) = spare
        .iter()
        .rposition(|c| matches!(c.target, IntentTarget::Native(_)))
    {
        let mut cand = spare.swap_remove(pos);
        cand.target = IntentTarget::Native(handler);
        assign_str_clear(&mut cand.label, handler.label());
        assign_str_clear(&mut cand.detail, detail);
        cand.is_default = false;
        cand.is_user_override = false;
        return cand;
    }
    if let Some(mut cand) = spare.pop() {
        stash_default_key(&mut cand.target, default_key_buf);
        cand.target = IntentTarget::Native(handler);
        assign_str_clear(&mut cand.label, handler.label());
        assign_str_clear(&mut cand.detail, detail);
        cand.is_default = false;
        cand.is_user_override = false;
        return cand;
    }
    let label_str = handler.label();
    let mut label = String::with_capacity(label_str.len().max(32));
    label.push_str(label_str);
    let mut det = String::with_capacity(detail.len().max(64));
    det.push_str(detail);
    IntentCandidate {
        target: IntentTarget::Native(handler),
        label,
        detail: det,
        is_default: false,
        is_user_override: false,
    }
}

fn recycle_container_candidate(
    spare: &mut Vec<IntentCandidate>,
    default_key_buf: &mut String,
    entry: &Entry,
    label: &str,
    media: MediaType,
    score: u8,
) -> IntentCandidate {
    if let Some(pos) = spare
        .iter()
        .rposition(|c| matches!(c.target, IntentTarget::Container { .. }))
    {
        let mut cand = spare.swap_remove(pos);
        if let IntentTarget::Container { ref mut key } = cand.target {
            key.clear();
            let _ = write_container_key(entry, key);
        }
        assign_str_clear(&mut cand.label, label);
        cand.detail.clear();
        write_container_detail(entry.program(), media, score, &mut cand.detail);
        cand.is_default = false;
        cand.is_user_override = false;
        return cand;
    }
    if let Some(mut cand) = spare.pop() {
        let mut key = core::mem::take(default_key_buf);
        let needed = (entry.image().len() + entry.program().len() + 24).max(64);
        if key.capacity() < needed {
            key.reserve(needed);
        }
        key.clear();
        let _ = write_container_key(entry, &mut key);
        cand.target = IntentTarget::Container { key };
        assign_str_clear(&mut cand.label, label);
        cand.detail.clear();
        write_container_detail(entry.program(), media, score, &mut cand.detail);
        cand.is_default = false;
        cand.is_user_override = false;
        return cand;
    }
    let mut key = String::with_capacity((entry.image().len() + entry.program().len() + 24).max(64));
    let _ = write_container_key(entry, &mut key);
    let mut lbl = String::with_capacity(label.len().max(32));
    lbl.push_str(label);
    let mut detail = String::with_capacity((48 + entry.program().len()).max(64));
    write_container_detail(entry.program(), media, score, &mut detail);
    IntentCandidate {
        target: IntentTarget::Container { key },
        label: lbl,
        detail,
        is_default: false,
        is_user_override: false,
    }
}

fn recycle_container_override_candidate(
    spare: &mut Vec<IntentCandidate>,
    default_key_buf: &mut String,
    key_str: &str,
    label: &str,
) -> IntentCandidate {
    if let Some(pos) = spare
        .iter()
        .rposition(|c| matches!(c.target, IntentTarget::Container { .. }))
    {
        let mut cand = spare.swap_remove(pos);
        if let IntentTarget::Container { ref mut key } = cand.target {
            assign_str_clear(key, key_str);
        }
        assign_str_clear(&mut cand.label, label);
        assign_str_clear(&mut cand.detail, "Linux container (saved default)");
        cand.is_default = true;
        cand.is_user_override = true;
        return cand;
    }
    if let Some(mut cand) = spare.pop() {
        let mut key = core::mem::take(default_key_buf);
        let needed = key_str.len().max(64);
        if key.capacity() < needed {
            key.reserve(needed);
        }
        assign_str_clear(&mut key, key_str);
        cand.target = IntentTarget::Container { key };
        assign_str_clear(&mut cand.label, label);
        assign_str_clear(&mut cand.detail, "Linux container (saved default)");
        cand.is_default = true;
        cand.is_user_override = true;
        return cand;
    }
    let mut key = String::with_capacity(key_str.len().max(64));
    key.push_str(key_str);
    let mut lbl = String::with_capacity(label.len().max(32));
    lbl.push_str(label);
    let mut det = String::with_capacity(64);
    det.push_str("Linux container (saved default)");
    IntentCandidate {
        target: IntentTarget::Container { key },
        label: lbl,
        detail: det,
        is_default: true,
        is_user_override: true,
    }
}

fn write_container_detail(program: &str, media: MediaType, score: u8, out: &mut String) {
    out.push_str("Linux container (");
    out.push_str(program);
    if media.is_link() {
        out.push(')');
    } else if score >= 2 {
        out.push_str(", live zero-copy grant)");
    } else {
        out.push_str(", live capability grant)");
    }
}

fn same_container_key(a: &Entry, b: &Entry) -> bool {
    a.image() == b.image()
        && a.program() == b.program()
        && a.render == b.render
        && a.vrbus == b.vrbus
        && a.openvr == b.openvr
}

fn score_catalog_entry(
    media: MediaType,
    verb: IntentVerb,
    entry: &Entry,
    programs: &[ProgramTypes],
) -> Option<u8> {
    if entry.vrbus || entry.vr_grant.is_some() || !(entry.allow_grants || media.is_link()) {
        return None;
    }
    let score = match opens_of(programs, entry) {
        None => container_affinity(media, verb, entry),
        Some(Opens::Types(types)) if types.is_empty() => container_affinity(media, verb, entry),
        Some(opens) => package_affinity(media, opens),
    };
    if media.is_link() && !opens_link(media, score, entry) {
        return None;
    }
    Some(score)
}

fn native_handles_link(media: MediaType, handler: NativeHandler) -> bool {
    media == MediaType::WebLink && handler == NativeHandler::WebReader
}

/// Resolves only the default target and user-override state without allocating candidates.
pub fn resolve_default_intent_for_kind(
    path: &str,
    is_dir: bool,
    magic: Option<&[u8]>,
    verb: Option<IntentVerb>,
    bindings: &[IntentBinding],
    catalog: &[Entry],
    programs: &[ProgramTypes],
) -> DefaultIntent {
    let media = if is_dir {
        MediaType::Directory
    } else {
        MediaType::detect(path, magic)
    };
    resolve_default_media(media, verb, bindings, catalog, programs)
}

/// Resolves only the default handler for `media` without allocating strings or vectors.
pub fn resolve_default_media(
    media: MediaType,
    verb: Option<IntentVerb>,
    bindings: &[IntentBinding],
    catalog: &[Entry],
    programs: &[ProgramTypes],
) -> DefaultIntent {
    let verb = verb.unwrap_or_else(|| IntentVerb::default_for(media));
    let mut best_score = 0u8;
    let mut best_idx = None;
    let mut eligible_stack = [0usize; 64];
    let mut eligible_len = 0usize;
    let mut overflow_seen: Vec<usize> = Vec::new();

    for (idx, entry) in catalog.iter().enumerate() {
        let Some(score) = score_catalog_entry(media, verb, entry, programs) else {
            continue;
        };
        let already = if overflow_seen.is_empty() {
            eligible_stack[..eligible_len]
                .iter()
                .any(|&prev| same_container_key(&catalog[prev], entry))
        } else {
            eligible_stack[..eligible_len]
                .iter()
                .chain(overflow_seen.iter())
                .any(|&prev| same_container_key(&catalog[prev], entry))
        };
        if already {
            continue;
        }
        if eligible_len < eligible_stack.len() {
            eligible_stack[eligible_len] = idx;
            eligible_len += 1;
        } else {
            overflow_seen.push(idx);
        }
        if score >= 2 && score > best_score {
            best_score = score;
            best_idx = Some(idx);
        }
    }

    if let Some(binding) = bindings.iter().find(|b| b.media == media && b.verb == verb) {
        match &binding.target {
            IntentTarget::Native(h) => {
                if !media.is_link() || native_handles_link(media, *h) {
                    return DefaultIntent {
                        media,
                        verb,
                        target: ResolvedDefaultTarget::Native(*h),
                        is_user_override: true,
                    };
                }
            }
            IntentTarget::Container { key } => {
                if media.is_link() {
                    if let Some(&idx) = eligible_stack[..eligible_len]
                        .iter()
                        .chain(overflow_seen.iter())
                        .find(|&&i| container_key_eq(&catalog[i], key))
                    {
                        return DefaultIntent {
                            media,
                            verb,
                            target: ResolvedDefaultTarget::Container { catalog_index: idx },
                            is_user_override: true,
                        };
                    }
                } else if let Some(idx) = catalog.iter().position(|e| container_key_eq(e, key)) {
                    return DefaultIntent {
                        media,
                        verb,
                        target: ResolvedDefaultTarget::Container { catalog_index: idx },
                        is_user_override: true,
                    };
                }
            }
        }
    }

    let target = match (media, verb) {
        (MediaType::WebLink | MediaType::MailLink, _) => best_idx
            .map(|catalog_index| ResolvedDefaultTarget::Container { catalog_index })
            .unwrap_or(ResolvedDefaultTarget::Native(NativeHandler::WebReader)),
        (MediaType::KiwixZim, _) => ResolvedDefaultTarget::Native(NativeHandler::KiwixReader),
        (MediaType::GgufModel, _) => ResolvedDefaultTarget::Native(NativeHandler::ModelsLoader),
        (_, IntentVerb::Edit) => ResolvedDefaultTarget::Native(NativeHandler::CodeEditor),
        (_, IntentVerb::AskAi) => ResolvedDefaultTarget::Native(NativeHandler::AiChat),
        (m, _) if m.is_audio() || m.is_video() || m.is_document() || m == MediaType::Archive => {
            best_idx
                .map(|catalog_index| ResolvedDefaultTarget::Container { catalog_index })
                .unwrap_or(ResolvedDefaultTarget::Native(NativeHandler::FilesPreview))
        }
        _ => ResolvedDefaultTarget::Native(NativeHandler::FilesPreview),
    };
    DefaultIntent {
        media,
        verb,
        target,
        is_user_override: false,
    }
}

/// Resolves the default handler and ordered "Open With..." candidates for a file path.
pub fn resolve_intent(
    path: &str,
    magic: Option<&[u8]>,
    verb: Option<IntentVerb>,
    bindings: &[IntentBinding],
    catalog: &[Entry],
) -> IntentResolution {
    resolve_intent_for_kind(path, false, magic, verb, bindings, catalog, &[])
}

/// Borrowed catalog, package MIME tables, and saved user bindings passed to
/// [`resolve_intent_for_kind_into`].
#[derive(Clone, Copy, Debug)]
pub struct IntentCatalog<'a> {
    pub bindings: &'a [IntentBinding],
    pub catalog: &'a [Entry],
    pub programs: &'a [ProgramTypes],
}

/// Resolves the default handler and ordered "Open With..." candidates into caller-owned
/// `out` and `scratch`, avoiding heap allocations once capacities are warmed.
pub fn resolve_intent_for_kind_into(
    path: &str,
    is_dir: bool,
    magic: Option<&[u8]>,
    verb: Option<IntentVerb>,
    catalog: IntentCatalog<'_>,
    scratch: &mut IntentScratch,
    out: &mut IntentResolution,
) {
    let media = if is_dir {
        MediaType::Directory
    } else {
        MediaType::detect(path, magic)
    };
    resolve_media_into(
        media,
        verb,
        catalog.bindings,
        catalog.catalog,
        catalog.programs,
        scratch,
        out,
    );
}

/// Resolves the default handler and ordered "Open With..." candidates for a file or directory path.
/// `programs` holds what the packages say about the programs of `catalog`.
pub fn resolve_intent_for_kind(
    path: &str,
    is_dir: bool,
    magic: Option<&[u8]>,
    verb: Option<IntentVerb>,
    bindings: &[IntentBinding],
    catalog: &[Entry],
    programs: &[ProgramTypes],
) -> IntentResolution {
    let media = if is_dir {
        MediaType::Directory
    } else {
        MediaType::detect(path, magic)
    };
    resolve_media(media, verb, bindings, catalog, programs)
}

/// Resolves the default handler and candidates for `media` directly into caller-owned `out` and
/// `scratch` with zero heap allocations once capacities are warmed.
pub fn resolve_media_into(
    media: MediaType,
    verb: Option<IntentVerb>,
    bindings: &[IntentBinding],
    catalog: &[Entry],
    programs: &[ProgramTypes],
    scratch: &mut IntentScratch,
    out: &mut IntentResolution,
) {
    let verb = verb.unwrap_or_else(|| IntentVerb::default_for(media));
    scratch.spare.append(&mut out.candidates);

    let push_native = |candidates: &mut Vec<IntentCandidate>,
                       scratch: &mut IntentScratch,
                       h: NativeHandler,
                       detail: &str| {
        if !candidates
            .iter()
            .any(|c| matches!(c.target, IntentTarget::Native(existing) if existing == h))
        {
            candidates.push(recycle_native_candidate(
                &mut scratch.spare,
                &mut scratch.default_key_buf,
                h,
                detail,
            ));
        }
    };

    // 1. Native CranOS handlers suited to this media type and verb.
    match media {
        MediaType::KiwixZim => {
            push_native(
                &mut out.candidates,
                scratch,
                NativeHandler::KiwixReader,
                "Read and search the archive",
            );
            push_native(
                &mut out.candidates,
                scratch,
                NativeHandler::FilesPreview,
                "Facts about the archive",
            );
        }
        MediaType::GgufModel => {
            push_native(
                &mut out.candidates,
                scratch,
                NativeHandler::ModelsLoader,
                "Load the model",
            );
            push_native(
                &mut out.candidates,
                scratch,
                NativeHandler::FilesPreview,
                "Facts about the model",
            );
        }
        MediaType::PlainText | MediaType::SourceCode | MediaType::Markdown | MediaType::Html => {
            push_native(
                &mut out.candidates,
                scratch,
                NativeHandler::FilesPreview,
                "Read the text",
            );
            push_native(
                &mut out.candidates,
                scratch,
                NativeHandler::CodeEditor,
                "Change the text",
            );
            push_native(
                &mut out.candidates,
                scratch,
                NativeHandler::AiChat,
                "Ask about the text",
            );
        }
        MediaType::Directory => {
            push_native(
                &mut out.candidates,
                scratch,
                NativeHandler::FilesPreview,
                "Open the folder",
            );
        }
        MediaType::WebLink => push_native(
            &mut out.candidates,
            scratch,
            NativeHandler::WebReader,
            "Read the text of the page",
        ),
        MediaType::MailLink => {}
        _ => {
            push_native(
                &mut out.candidates,
                scratch,
                NativeHandler::FilesPreview,
                "Facts and first bytes of the file",
            );
        }
    }
    if verb == IntentVerb::Edit {
        push_native(
            &mut out.candidates,
            scratch,
            NativeHandler::CodeEditor,
            "Change the text",
        );
    } else if verb == IntentVerb::AskAi {
        push_native(
            &mut out.candidates,
            scratch,
            NativeHandler::AiChat,
            "Ask about the text",
        );
    }

    // 2. Installed Linux containers (skipping dedicated VR headset game entries by default).
    let mut stack_scored = [(0u8, 0usize); 32];
    let mut stack_len = 0usize;
    scratch.scored_scratch.clear();
    for (idx, entry) in catalog.iter().enumerate() {
        let Some(score) = score_catalog_entry(media, verb, entry, programs) else {
            continue;
        };
        let dup = if scratch.scored_scratch.is_empty() {
            stack_scored[..stack_len]
                .iter()
                .any(|&(_, prev)| same_container_key(&catalog[prev], entry))
        } else {
            scratch
                .scored_scratch
                .iter()
                .any(|&(_, prev)| same_container_key(&catalog[prev], entry))
        };
        if dup {
            continue;
        }
        if scratch.scored_scratch.is_empty() && stack_len < stack_scored.len() {
            stack_scored[stack_len] = (score, idx);
            stack_len += 1;
        } else {
            if scratch.scored_scratch.is_empty() {
                scratch
                    .scored_scratch
                    .extend_from_slice(&stack_scored[..stack_len]);
                stack_len = 0;
            }
            scratch.scored_scratch.push((score, idx));
        }
    }

    let scored_slice: &mut [(u8, usize)] = if scratch.scored_scratch.is_empty() {
        &mut stack_scored[..stack_len]
    } else {
        scratch.scored_scratch.as_mut_slice()
    };
    scored_slice.sort_by_key(|item| core::cmp::Reverse(item.0));
    let best_container_idx = scored_slice
        .first()
        .filter(|&&(score, _)| score >= 2)
        .map(|&(_, idx)| idx);
    for &(score, idx) in scored_slice.iter() {
        let entry = &catalog[idx];
        out.candidates.push(recycle_container_candidate(
            &mut scratch.spare,
            &mut scratch.default_key_buf,
            entry,
            &entry.label,
            media,
            score,
        ));
    }

    // 3. Determine default target: saved user override first, then built-in CranOS policy.
    let mut is_user_override = false;
    let user_binding = bindings
        .iter()
        .find(|b| b.media == media && b.verb == verb)
        .filter(|b| target_available(&b.target, catalog))
        // A saved choice gives no network permission to a program that has none now.
        .filter(|b| !media.is_link() || out.candidates.iter().any(|c| c.target == b.target));

    out.media = media;
    out.verb = verb;

    if let Some(binding) = user_binding {
        is_user_override = true;
        if !out.candidates.iter().any(|c| c.target == binding.target) {
            let cand = match &binding.target {
                IntentTarget::Native(h) => recycle_native_candidate(
                    &mut scratch.spare,
                    &mut scratch.default_key_buf,
                    *h,
                    "Native CranOS app (saved default)",
                ),
                IntentTarget::Container { key } => {
                    let label = catalog
                        .iter()
                        .find(|e| container_key_eq(e, key))
                        .map_or(key.as_str(), |e| e.label.as_str());
                    recycle_container_override_candidate(
                        &mut scratch.spare,
                        &mut scratch.default_key_buf,
                        key,
                        label,
                    )
                }
            };
            out.candidates.insert(0, cand);
        }
        match &binding.target {
            IntentTarget::Native(h) => {
                assign_default_native(&mut out.default, &mut scratch.default_key_buf, *h);
            }
            IntentTarget::Container { key } => {
                assign_default_container_key(&mut out.default, &mut scratch.default_key_buf, key);
            }
        }
        out.is_user_override = true;
    } else {
        match (media, verb) {
            (MediaType::WebLink | MediaType::MailLink, _) => {
                set_default_best_or_native(
                    &mut out.default,
                    &mut scratch.default_key_buf,
                    catalog,
                    best_container_idx,
                    NativeHandler::WebReader,
                );
            }
            (MediaType::KiwixZim, _) => {
                assign_default_native(
                    &mut out.default,
                    &mut scratch.default_key_buf,
                    NativeHandler::KiwixReader,
                );
            }
            (MediaType::GgufModel, _) => {
                assign_default_native(
                    &mut out.default,
                    &mut scratch.default_key_buf,
                    NativeHandler::ModelsLoader,
                );
            }
            (_, IntentVerb::Edit) => {
                assign_default_native(
                    &mut out.default,
                    &mut scratch.default_key_buf,
                    NativeHandler::CodeEditor,
                );
            }
            (_, IntentVerb::AskAi) => {
                assign_default_native(
                    &mut out.default,
                    &mut scratch.default_key_buf,
                    NativeHandler::AiChat,
                );
            }
            (m, _)
                if m.is_audio() || m.is_video() || m.is_document() || m == MediaType::Archive =>
            {
                set_default_best_or_native(
                    &mut out.default,
                    &mut scratch.default_key_buf,
                    catalog,
                    best_container_idx,
                    NativeHandler::FilesPreview,
                );
            }
            _ => {
                assign_default_native(
                    &mut out.default,
                    &mut scratch.default_key_buf,
                    NativeHandler::FilesPreview,
                );
            }
        }
        out.is_user_override = false;
    }

    for cand in &mut out.candidates {
        if cand.target == out.default {
            cand.is_default = true;
            cand.is_user_override = is_user_override;
        }
    }
    if let Some(pos) = out.candidates.iter().position(|c| c.is_default)
        && pos != 0
    {
        out.candidates[..=pos].rotate_right(1);
    }
}

fn set_default_best_or_native(
    default: &mut IntentTarget,
    default_key_buf: &mut String,
    catalog: &[Entry],
    best_container_idx: Option<usize>,
    fallback: NativeHandler,
) {
    if let Some(idx) = best_container_idx {
        let entry = &catalog[idx];
        match default {
            IntentTarget::Container { key } => {
                key.clear();
                let _ = write_container_key(entry, key);
            }
            _ => {
                let mut key = core::mem::take(default_key_buf);
                let needed = entry.image().len() + entry.program().len() + 24;
                if key.capacity() < needed {
                    key.reserve(needed.max(64));
                }
                key.clear();
                let _ = write_container_key(entry, &mut key);
                *default = IntentTarget::Container { key };
            }
        }
    } else {
        assign_default_native(default, default_key_buf, fallback);
    }
}

/// Resolves the default handler and the candidates for a type. A link has no file, so it uses this.
/// `candidates` is empty when nothing can open the type.
pub fn resolve_media(
    media: MediaType,
    verb: Option<IntentVerb>,
    bindings: &[IntentBinding],
    catalog: &[Entry],
    programs: &[ProgramTypes],
) -> IntentResolution {
    let mut scratch = IntentScratch::new();
    let mut out = IntentResolution {
        media,
        verb: verb.unwrap_or_else(|| IntentVerb::default_for(media)),
        default: IntentTarget::Native(NativeHandler::FilesPreview),
        is_user_override: false,
        candidates: Vec::new(),
    };
    resolve_media_into(
        media,
        verb,
        bindings,
        catalog,
        programs,
        &mut scratch,
        &mut out,
    );
    out
}

fn target_available(target: &IntentTarget, catalog: &[Entry]) -> bool {
    match target {
        IntentTarget::Native(_) => true,
        IntentTarget::Container { key } => catalog.iter().any(|e| container_key_eq(e, key)),
    }
}

// How well a program fits a file: 3 for a listed type, 2 for a type that every browser shows,
// 1 for another type and 0 for a program that takes no file.
fn package_affinity(media: MediaType, opens: &Opens) -> u8 {
    if *opens == Opens::Nothing {
        0
    } else if opens.lists(media) {
        3
    } else if opens.is_browser()
        && (media.is_image()
            || matches!(
                media,
                MediaType::Html
                    | MediaType::Pdf
                    | MediaType::Directory
                    | MediaType::PlainText
                    | MediaType::VideoMp4
                    | MediaType::VideoWebm
                    | MediaType::AudioFlac
                    | MediaType::AudioMp3
                    | MediaType::AudioWav
                    | MediaType::AudioOgg
                    | MediaType::AudioAac
            ))
    {
        2
    } else {
        1
    }
}

// A link is offered only to a program that opens its scheme. A web page also needs the network.
fn opens_link(media: MediaType, score: u8, entry: &Entry) -> bool {
    score >= 3 && (media != MediaType::WebLink || entry.web)
}

fn contains_ascii_ignore_case(haystack: &str, needle: &str) -> bool {
    if needle.is_empty() {
        return true;
    }
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle.as_bytes()))
}

fn is_browser_entry(prog: &str, label: &str) -> bool {
    contains_ascii_ignore_case(prog, "chrome")
        || contains_ascii_ignore_case(prog, "chromium")
        || contains_ascii_ignore_case(prog, "firefox")
        || contains_ascii_ignore_case(prog, "web")
        || contains_ascii_ignore_case(label, "chrome")
        || contains_ascii_ignore_case(label, "browser")
}

fn is_editor_entry(prog: &str) -> bool {
    contains_ascii_ignore_case(prog, "code")
        || contains_ascii_ignore_case(prog, "vim")
        || contains_ascii_ignore_case(prog, "nvim")
        || contains_ascii_ignore_case(prog, "gedit")
        || contains_ascii_ignore_case(prog, "kate")
}

// Guesses from the program name. Only an image from an older builder needs this.
fn container_affinity(media: MediaType, verb: IntentVerb, entry: &Entry) -> u8 {
    let prog = entry.program();
    let label = &entry.label;

    if verb == IntentVerb::Edit && is_editor_entry(prog) {
        return 3;
    }
    match media {
        MediaType::Directory => {
            let is_file_manager = contains_ascii_ignore_case(prog, "ranger")
                || contains_ascii_ignore_case(prog, "mc")
                || contains_ascii_ignore_case(prog, "yazi")
                || contains_ascii_ignore_case(prog, "lf")
                || contains_ascii_ignore_case(prog, "vifm")
                || contains_ascii_ignore_case(prog, "nautilus")
                || contains_ascii_ignore_case(prog, "dolphin")
                || contains_ascii_ignore_case(prog, "thunar")
                || contains_ascii_ignore_case(label, "file manager")
                || contains_ascii_ignore_case(label, "ranger");
            if is_file_manager {
                3
            } else if is_browser_entry(prog, label) {
                2
            } else {
                1
            }
        }
        MediaType::Html | MediaType::WebLink => {
            if is_browser_entry(prog, label) {
                3
            } else {
                1
            }
        }
        MediaType::Pdf => {
            let is_pdf = contains_ascii_ignore_case(prog, "evince")
                || contains_ascii_ignore_case(prog, "zathura")
                || contains_ascii_ignore_case(prog, "okular")
                || is_browser_entry(prog, label);
            if is_pdf { 3 } else { 1 }
        }
        m if m.is_audio() => {
            let is_audio = contains_ascii_ignore_case(prog, "audacious")
                || contains_ascii_ignore_case(prog, "mpv")
                || contains_ascii_ignore_case(prog, "vlc")
                || contains_ascii_ignore_case(label, "audio")
                || contains_ascii_ignore_case(label, "music");
            if is_audio {
                3
            } else if is_browser_entry(prog, label) {
                2
            } else {
                1
            }
        }
        m if m.is_video() => {
            let is_video = contains_ascii_ignore_case(prog, "mpv")
                || contains_ascii_ignore_case(prog, "vlc")
                || contains_ascii_ignore_case(prog, "ffplay")
                || is_browser_entry(prog, label);
            if is_video { 3 } else { 1 }
        }
        m if m.is_image() => {
            let is_image = contains_ascii_ignore_case(prog, "gimp")
                || contains_ascii_ignore_case(prog, "feh")
                || contains_ascii_ignore_case(prog, "eog")
                || contains_ascii_ignore_case(prog, "loupe")
                || contains_ascii_ignore_case(prog, "imv")
                || is_browser_entry(prog, label);
            if is_image { 2 } else { 1 }
        }
        MediaType::SourceCode | MediaType::PlainText | MediaType::Markdown
            if is_editor_entry(prog) =>
        {
            2
        }
        _ => 1,
    }
}

/// Sanitizes a host path into caller-owned `out` as `open/<name>` for `CRWS0001` with zero
/// heap allocations once `out` has sufficient capacity.
pub fn sanitize_open_filename_into(path: &str, out: &mut String) -> Result<(), &'static str> {
    let trimmed = path.trim().trim_end_matches('/');
    let base = trimmed
        .rsplit(['/', ':'])
        .next()
        .unwrap_or("")
        .trim_start_matches('.');
    if base.is_empty() {
        return Err("intent path has no filename");
    }

    let (raw_stem, ext_suffix) = match base.rsplit_once('.') {
        Some((s, e))
            if !s.is_empty()
                && !e.is_empty()
                && e.len() <= 16
                && e.bytes().all(|b| b.is_ascii_alphanumeric()) =>
        {
            (s, Some(e))
        }
        _ => (base, None),
    };

    let stem_max = if let Some(ext) = ext_suffix {
        let ext_budget = ext.len() + 1;
        MAX_OPEN_FILENAME_LEN.saturating_sub(ext_budget).max(1)
    } else {
        MAX_OPEN_FILENAME_LEN
    };

    out.clear();
    out.reserve(5 + MAX_OPEN_FILENAME_LEN);
    out.push_str("open/");
    let prefix_len = out.len();

    let sanitize_ch = |ch: char| {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            ch
        } else {
            '_'
        }
    };

    let first_non_dot = raw_stem.chars().map(sanitize_ch).find(|&c| c != '.');
    match first_non_dot {
        None => {
            for b in "file".bytes().take(stem_max) {
                out.push(b as char);
            }
        }
        Some(first) => {
            if !first.is_ascii_alphanumeric() {
                for b in "f_".bytes().take(stem_max) {
                    out.push(b as char);
                }
            }
            let mut skipped_leading_dots = true;
            for ch in raw_stem.chars() {
                if out.len() - prefix_len >= stem_max {
                    break;
                }
                let s_ch = sanitize_ch(ch);
                if skipped_leading_dots && s_ch == '.' {
                    continue;
                }
                skipped_leading_dots = false;
                out.push(s_ch);
            }
        }
    }

    if let Some(ext) = ext_suffix {
        while out.len() > prefix_len + 1 && out.ends_with('.') {
            out.pop();
        }
        out.push('.');
        out.push_str(ext);
    }

    let safe = &out[prefix_len..];
    if safe.is_empty() || safe == "." || safe == ".." {
        out.clear();
        return Err("sanitized filename is empty");
    }
    Ok(())
}

/// Sanitizes a host path into a workspace-safe relative path `open/<name>` for `CRWS0001`.
/// Guarantees a leading ASCII alphanumeric character (matching `launch.sh`) and preserves
/// valid file extensions even when truncating long filenames to `MAX_OPEN_FILENAME_LEN`.
pub fn sanitize_open_filename(path: &str) -> Result<String, &'static str> {
    let mut out = String::new();
    sanitize_open_filename_into(path, &mut out)?;
    Ok(out)
}

fn push_u64_dec(out: &mut String, mut v: u64) {
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    loop {
        digits[len] = b'0' + (v % 10) as u8;
        len += 1;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    let mut ordered = [0u8; 20];
    for i in 0..len {
        ordered[i] = digits[len - 1 - i];
    }
    if let Ok(s) = core::str::from_utf8(&ordered[..len]) {
        out.push_str(s);
    }
}

fn push_u16_hex_prefixed(out: &mut String, v: u16) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 6];
    let mut started = false;
    buf[0] = b'0';
    buf[1] = b'x';
    let mut len = 2usize;
    for shift in [12u32, 8, 4, 0] {
        let nib = ((v >> shift) & 0x0F) as usize;
        if nib != 0 || started || shift == 0 {
            started = true;
            buf[len] = HEX[nib];
            len += 1;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[..len]) {
        out.push_str(s);
    }
}

/// Writes a clean, human-readable native metadata preview for binary, image, media, and archive
/// files directly into `out` without intermediate `format!` allocations.
pub fn describe_binary_preview_into(
    path: &str,
    media: MediaType,
    total_size: u64,
    head: &[u8],
    out: &mut String,
) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    out.clear();
    out.reserve(256 + head.len().min(128) * 5);
    out.push_str("File: ");
    out.push_str(path);
    out.push_str("\nType: ");
    out.push_str(media.mime());
    out.push_str(" (");
    out.push_str(media.category());
    out.push_str(")\nSize: ");
    push_u64_dec(out, total_size);
    out.push_str(" bytes\n");

    match media {
        MediaType::ImagePng => {
            if head.len() >= 24
                && head.starts_with(b"\x89PNG\r\n\x1a\n")
                && &head[12..16] == b"IHDR"
            {
                let w = u32::from_be_bytes([head[16], head[17], head[18], head[19]]);
                let h = u32::from_be_bytes([head[20], head[21], head[22], head[23]]);
                let depth = head.get(24).copied().unwrap_or(0);
                let color = head.get(25).copied().unwrap_or(0);
                out.push_str("PNG IHDR: ");
                push_u64_dec(out, u64::from(w));
                out.push_str(" x ");
                push_u64_dec(out, u64::from(h));
                out.push_str(" px, bit_depth=");
                push_u64_dec(out, u64::from(depth));
                out.push_str(", color_type=");
                push_u64_dec(out, u64::from(color));
                out.push('\n');
            }
        }
        MediaType::ImageBmp => {
            if head.len() >= 26 && head.starts_with(b"BM") {
                let w = i32::from_le_bytes([head[18], head[19], head[20], head[21]]);
                let h = i32::from_le_bytes([head[22], head[23], head[24], head[25]]).abs();
                out.push_str("BMP DIB: ");
                if w < 0 {
                    out.push('-');
                    push_u64_dec(out, w.unsigned_abs() as u64);
                } else {
                    push_u64_dec(out, w as u64);
                }
                out.push_str(" x ");
                push_u64_dec(out, h as u64);
                out.push_str(" px\n");
            }
        }
        MediaType::ImageJpeg => {
            if let Some((w, h)) = parse_jpeg_dimensions(head) {
                out.push_str("JPEG SOF: ");
                push_u64_dec(out, u64::from(w));
                out.push_str(" x ");
                push_u64_dec(out, u64::from(h));
                out.push_str(" px\n");
            }
        }
        MediaType::ElfBinary => {
            if head.len() >= 20 && head.starts_with(b"\x7fELF") {
                let class = if head[4] == 2 { "ELF64" } else { "ELF32" };
                let machine = u16::from_le_bytes([head[18], head[19]]);
                out.push_str("ELF Header: ");
                out.push_str(class);
                out.push_str(", e_machine=");
                push_u16_hex_prefixed(out, machine);
                out.push('\n');
            }
        }
        MediaType::Pdf => {
            if let Some(first_line) = head.split(|&b| b == b'\n' || b == b'\r').next()
                && let Ok(hdr) = core::str::from_utf8(first_line)
            {
                out.push_str("PDF Header: ");
                out.push_str(hdr);
                out.push('\n');
            }
        }
        MediaType::VideoMp4 if head.len() >= 12 && &head[4..8] == b"ftyp" => {
            let brand = core::str::from_utf8(&head[8..12]).unwrap_or("????");
            out.push_str("ISO BMFF ftyp brand: '");
            out.push_str(brand);
            out.push_str("'\n");
        }
        _ => {}
    }
    let dump_len = head.len().min(128);
    if dump_len > 0 {
        out.push_str("\nHeader Hex:\n");
        let mut row = [b' '; 73];
        for (row_idx, chunk) in head[..dump_len].chunks(16).enumerate() {
            let off = row_idx * 16;
            row[0] = HEX[(off >> 12) & 0x0F];
            row[1] = HEX[(off >> 8) & 0x0F];
            row[2] = HEX[(off >> 4) & 0x0F];
            row[3] = HEX[off & 0x0F];
            row[4] = b':';
            row[5] = b' ';
            let mut pos = 6usize;
            for &b in chunk {
                row[pos] = HEX[(b >> 4) as usize];
                row[pos + 1] = HEX[(b & 0x0F) as usize];
                row[pos + 2] = b' ';
                pos += 3;
            }
            while pos < 54 {
                row[pos] = b' ';
                pos += 1;
            }
            row[pos] = b'|';
            pos += 1;
            for &b in chunk {
                row[pos] = if (0x20..0x7f).contains(&b) { b } else { b'.' };
                pos += 1;
            }
            row[pos] = b'|';
            row[pos + 1] = b'\n';
            if let Ok(line) = core::str::from_utf8(&row[..pos + 2]) {
                out.push_str(line);
            }
        }
    }
}

/// Produces a clean, human-readable native metadata preview for binary, image, media,
/// and archive files (never garbled lossy UTF-8).
pub fn describe_binary_preview(
    path: &str,
    media: MediaType,
    total_size: u64,
    head: &[u8],
) -> String {
    let mut out = String::with_capacity(256 + head.len().min(128) * 5);
    describe_binary_preview_into(path, media, total_size, head, &mut out);
    out
}

fn parse_jpeg_dimensions(data: &[u8]) -> Option<(u16, u16)> {
    if data.len() < 4 || data[0] != 0xFF || data[1] != 0xD8 {
        return None;
    }
    let mut i = 2usize;
    while i + 4 <= data.len() {
        if data[i] != 0xFF {
            i += 1;
            continue;
        }
        while i < data.len() && data[i] == 0xFF {
            i += 1;
        }
        if i >= data.len() {
            break;
        }
        let marker = data[i];
        i += 1;
        if marker == 0xD9 || marker == 0xDA {
            break;
        }
        if i + 2 > data.len() {
            break;
        }
        let seg_len = u16::from_be_bytes([data[i], data[i + 1]]) as usize;
        if seg_len < 2 || i + seg_len > data.len() {
            break;
        }
        if matches!(marker, 0xC0..=0xC3) && seg_len >= 7 {
            let h = u16::from_be_bytes([data[i + 3], data[i + 4]]);
            let w = u16::from_be_bytes([data[i + 5], data[i + 6]]);
            return Some((w, h));
        }
        i += seg_len;
    }
    None
}

fn extension_slice(path: &str) -> Option<&str> {
    let base = path
        .trim()
        .trim_end_matches('/')
        .rsplit(['/', ':'])
        .next()?;
    let (_, ext) = base.rsplit_once('.')?;
    if ext.is_empty() || ext.len() > 16 {
        return None;
    }
    Some(ext)
}

fn looks_like_utf8_text(bytes: &[u8]) -> bool {
    let sample = &bytes[..bytes.len().min(512)];
    if sample.is_empty() || sample.contains(&0) {
        return false;
    }
    core::str::from_utf8(sample).is_ok()
}

/// A program from kept memory has this time to ask for its item. The time starts when the guest runs
/// again.
pub const KEPT_OPEN_NS: u64 = 5_000_000_000;

/// A file or an address for a program that comes back from its kept memory. A guest that can open
/// one more item asks the desktop for items all the time. An older guest never asks. It would lose
/// the item without a word.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct KeptOpen {
    name: Option<String>,
    until_ns: Option<u64>,
}

impl KeptOpen {
    pub fn file(name: &str) -> Self {
        Self {
            name: Some(name.into()),
            until_ns: None,
        }
    }

    pub fn address() -> Self {
        Self {
            name: None,
            until_ns: None,
        }
    }

    /// The guest runs again. Before this moment its programs stand still and have no GPU.
    pub fn wake(&mut self, now_ns: u64) {
        self.until_ns
            .get_or_insert(now_ns.saturating_add(KEPT_OPEN_NS));
    }

    pub fn is_awake(&self) -> bool {
        self.until_ns.is_some()
    }

    pub fn is_lost(&self, now_ns: u64) -> bool {
        self.until_ns.is_some_and(|until| now_ns >= until)
    }

    /// Writes the lost-item notice directly into caller buffer `out` with zero heap allocations
    /// once `out` has capacity.
    pub fn lost_text_into(&self, program: &str, out: &mut String) {
        let (what, again) = match &self.name {
            Some(name) => (name.as_str(), "file"),
            None => ("the address", "address"),
        };
        out.clear();
        out.reserve(program.len() + what.len() + 72);
        out.push_str(program);
        out.push_str(" came back as you left it and cannot open ");
        out.push_str(what);
        out.push_str(". Quit it, then open the ");
        out.push_str(again);
        out.push_str(" again.");
    }

    pub fn lost_text(&self, program: &str) -> String {
        let mut out = String::new();
        self.lost_text_into(program, &mut out);
        out
    }
}
