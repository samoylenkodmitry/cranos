//! Typed MIME/media-type detection and intent routing between native CranOS apps
//! and isolated Linux containers.
//!
//! File handoff to Linux containers is strictly single-file capability-scoped:
//! the host validates and copies only the explicitly selected file into the
//! guest's temporary `CRWS0001` workspace (`open/<sanitized_name>`).

use alloc::{format, string::String, vec::Vec};

use crate::app_model::is_package_builder;
use crate::linux_app::Entry;
use crate::program_types::{Opens, ProgramTypes, opens_of};
use crate::system_config::{container_key, valid_container_key};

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
        if let Some(ext) = extension_lowercase(path) {
            match ext.as_str() {
                "txt" | "log" | "csv" | "tsv" | "ini" | "conf" | "cfg" | "env" => {
                    return Self::PlainText;
                }
                "rs" | "c" | "h" | "cc" | "cpp" | "hpp" | "py" | "sh" | "bash" | "toml"
                | "json" | "yaml" | "yml" | "xml" | "wgsl" | "glsl" | "asm" | "s" | "ld"
                | "cranscript" | "js" | "ts" | "css" | "sql" => return Self::SourceCode,
                "md" | "markdown" => return Self::Markdown,
                "html" | "htm" | "xhtml" => return Self::Html,
                "zim" => return Self::KiwixZim,
                "gguf" => return Self::GgufModel,
                "png" => return Self::ImagePng,
                "jpg" | "jpeg" => return Self::ImageJpeg,
                "bmp" => return Self::ImageBmp,
                "webp" => return Self::ImageWebp,
                "gif" => return Self::ImageGif,
                "svg" => return Self::ImageSvg,
                "mp4" | "m4v" | "mov" => return Self::VideoMp4,
                "mkv" => return Self::VideoMkv,
                "webm" => return Self::VideoWebm,
                "avi" => return Self::VideoAvi,
                "flac" => return Self::AudioFlac,
                "mp3" => return Self::AudioMp3,
                "wav" => return Self::AudioWav,
                "ogg" | "opus" => return Self::AudioOgg,
                "m4a" | "aac" => return Self::AudioAac,
                "pdf" => return Self::Pdf,
                "odt" | "ott" | "docx" | "doc" | "rtf" => return Self::TextDocument,
                "ods" | "xlsx" | "xls" => return Self::Spreadsheet,
                "odp" | "pptx" | "ppt" => return Self::Presentation,
                "epub" => return Self::Ebook,
                "zip" | "tar" | "gz" | "tgz" | "xz" | "txz" | "zst" | "7z" | "rar" => return Self::Archive,
                "elf" | "efi" => return Self::ElfBinary,
                "img" | "iso" | "raw" | "qcow2" => return Self::DiskImage,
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
            Self::Pdf | Self::TextDocument | Self::Spreadsheet | Self::Presentation | Self::Ebook => "Document",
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
            Self::FilesPreview => "Files Preview",
            Self::CodeEditor => "Code Studio",
            Self::KiwixReader => "Kiwix Reader",
            Self::WebReader => "Web Reader",
            Self::ModelsLoader => "Models & GPU",
            Self::AiChat => "AI Chat",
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
    pub fn encode(&self) -> Result<String, &'static str> {
        match self {
            Self::Native(h) => Ok(format!("native:{}", h.id())),
            Self::Container { key } => {
                if !valid_container_key(key) {
                    return Err("invalid intent container key");
                }
                Ok(format!("container:{key}"))
            }
        }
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
    /// The program names this type, or the person chose it. A menu shows the others in a second list.
    pub fits: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct IntentResolution {
    pub media: MediaType,
    pub verb: IntentVerb,
    pub default: IntentTarget,
    pub is_user_override: bool,
    pub candidates: Vec<IntentCandidate>,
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

/// Resolves the default handler and the candidates for a type. A link has no file, so it uses this.
/// `candidates` is empty when nothing can open the type.
pub fn resolve_media(
    media: MediaType,
    verb: Option<IntentVerb>,
    bindings: &[IntentBinding],
    catalog: &[Entry],
    programs: &[ProgramTypes],
) -> IntentResolution {
    let verb = verb.unwrap_or_else(|| IntentVerb::default_for(media));

    let mut candidates: Vec<IntentCandidate> = Vec::new();
    let mut push_native = |h: NativeHandler, detail: &str| {
        let target = IntentTarget::Native(h);
        if !candidates.iter().any(|c| c.target == target) {
            candidates.push(IntentCandidate {
                target,
                label: String::from(h.label()),
                detail: String::from(detail),
                is_default: false,
                is_user_override: false,
                fits: true,
            });
        }
    };

    // 1. Native CranOS handlers suited to this media type and verb.
    match media {
        MediaType::KiwixZim => {
            push_native(NativeHandler::KiwixReader, "Native offline ZIM search & reader");
            push_native(NativeHandler::FilesPreview, "Inspect ZIM header metadata");
        }
        MediaType::GgufModel => {
            push_native(NativeHandler::ModelsLoader, "Native bare-metal LLM loader");
            push_native(NativeHandler::FilesPreview, "Inspect GGUF header metadata");
        }
        MediaType::PlainText | MediaType::SourceCode | MediaType::Markdown => {
            push_native(NativeHandler::FilesPreview, "Native inline text preview");
            push_native(NativeHandler::CodeEditor, "Native Code Studio editor");
            push_native(NativeHandler::AiChat, "Send excerpt to local LLM");
        }
        MediaType::Html => {
            push_native(NativeHandler::FilesPreview, "Native source & text preview");
            push_native(NativeHandler::CodeEditor, "Edit HTML in Code Studio");
            push_native(NativeHandler::AiChat, "Send excerpt to local LLM");
        }
        MediaType::Directory => {
            push_native(NativeHandler::FilesPreview, "Browse folder in CranOS Files");
        }
        MediaType::WebLink => push_native(NativeHandler::WebReader, "Text of the page in CranOS Web"),
        MediaType::MailLink => {}
        _ => {
            push_native(NativeHandler::FilesPreview, "Native metadata & hex preview");
        }
    }
    if verb == IntentVerb::Edit {
        push_native(NativeHandler::CodeEditor, "Native Code Studio editor");
    } else if verb == IntentVerb::AskAi {
        push_native(NativeHandler::AiChat, "Send excerpt to local LLM");
    }

    // 2. Installed Linux containers (skipping dedicated VR headset game entries by default).
    let mut scored_containers: Vec<(u8, IntentCandidate)> = Vec::new();
    for entry in catalog {
        if entry.vrbus || entry.vr_grant.is_some() || !(entry.allow_grants || media.is_link()) || is_package_builder(entry) {
            continue;
        }
        let score = match opens_of(programs, entry) {
            // An empty list of types says nothing about the file.
            None => container_affinity(media, verb, entry),
            Some(Opens::Types(types)) if types.is_empty() => container_affinity(media, verb, entry),
            Some(opens) => package_affinity(media, opens),
        };
        if media.is_link() && !opens_link(media, score, entry) {
            continue;
        }
        let key = container_key(entry);
        let target = IntentTarget::Container { key };
        if scored_containers.iter().any(|(_, c)| c.target == target) {
            continue;
        }
        let detail = if media.is_link() {
            format!("Linux container ({})", entry.program())
        } else if score >= 2 {
            format!("Linux container ({}, live zero-copy grant)", entry.program())
        } else {
            format!("Linux container ({}, live capability grant)", entry.program())
        };
        scored_containers.push((
            score,
            IntentCandidate {
                target,
                label: entry.label.clone(),
                detail,
                is_default: false,
                is_user_override: false,
                fits: score >= 2,
            },
        ));
    }
    scored_containers.sort_by(|a, b| b.0.cmp(&a.0));
    let best_container = scored_containers
        .first()
        .filter(|(score, _)| *score >= 2)
        .map(|(_, c)| c.target.clone());
    for (_, cand) in scored_containers {
        candidates.push(cand);
    }

    // 3. Determine default target: saved user override first, then built-in CranOS policy.
    let mut is_user_override = false;
    let user_target = bindings
        .iter()
        .find(|b| b.media == media && b.verb == verb)
        .map(|b| &b.target)
        .filter(|target| target_available(target, catalog))
        // A saved choice gives no network permission to a program that has none now.
        .filter(|target| !media.is_link() || candidates.iter().any(|c| c.target == **target))
        .cloned();

    let default = if let Some(target) = user_target {
        is_user_override = true;
        // Ensure a valid user override pointing to any installed container/native app is listed.
        if !candidates.iter().any(|c| c.target == target) {
            let (label, detail) = match &target {
                IntentTarget::Native(h) => (
                    String::from(h.label()),
                    String::from("Native CranOS app (saved default)"),
                ),
                IntentTarget::Container { key } => {
                    let label = catalog
                        .iter()
                        .find(|e| container_key(e) == *key)
                        .map(|e| e.label.clone())
                        .unwrap_or_else(|| key.clone());
                    (label, String::from("Linux container (saved default)"))
                }
            };
            candidates.insert(
                0,
                IntentCandidate {
                    target: target.clone(),
                    label,
                    detail,
                    is_default: true,
                    is_user_override: true,
                    fits: true,
                },
            );
        }
        target
    } else {
        match (media, verb) {
            (MediaType::WebLink | MediaType::MailLink, _) => {
                best_container.unwrap_or(IntentTarget::Native(NativeHandler::WebReader))
            }
            (MediaType::KiwixZim, _) => IntentTarget::Native(NativeHandler::KiwixReader),
            (MediaType::GgufModel, _) => IntentTarget::Native(NativeHandler::ModelsLoader),
            (_, IntentVerb::Edit) => IntentTarget::Native(NativeHandler::CodeEditor),
            (_, IntentVerb::AskAi) => IntentTarget::Native(NativeHandler::AiChat),
            (m, _) if m.is_audio() || m.is_video() || m.is_document() || m == MediaType::Archive => best_container
                .unwrap_or(IntentTarget::Native(NativeHandler::FilesPreview)),
            _ => IntentTarget::Native(NativeHandler::FilesPreview),
        }
    };

    for cand in &mut candidates {
        if cand.target == default {
            cand.is_default = true;
            cand.is_user_override = is_user_override;
            cand.fits = true;
        }
    }
    // Move default candidate to the top for predictable UI and keyboard focus.
    if let Some(pos) = candidates.iter().position(|c| c.is_default)
        && pos != 0
    {
        let top = candidates.remove(pos);
        candidates.insert(0, top);
    }

    IntentResolution {
        media,
        verb,
        default,
        is_user_override,
        candidates,
    }
}

fn target_available(target: &IntentTarget, catalog: &[Entry]) -> bool {
    match target {
        IntentTarget::Native(_) => true,
        IntentTarget::Container { key } => catalog.iter().any(|e| container_key(e) == *key && !is_package_builder(e)),
    }
}

/// How well a program fits a file: 3 for a listed type, 2 for a type that every browser shows,
/// 1 for another type and 0 for a program that takes no file.
fn package_affinity(media: MediaType, opens: &Opens) -> u8 {
    if *opens == Opens::Nothing {
        0
    } else if opens.lists(media) {
        3
    } else if opens.is_browser()
        && (media.is_image()
            || matches!(
                media,
                MediaType::Html | MediaType::Pdf | MediaType::Directory | MediaType::PlainText
                    | MediaType::VideoMp4 | MediaType::VideoWebm | MediaType::AudioFlac
                    | MediaType::AudioMp3 | MediaType::AudioWav | MediaType::AudioOgg | MediaType::AudioAac
            ))
    {
        2
    } else {
        1
    }
}

/// A link is offered only to a program that opens its scheme. A web page also needs the network.
fn opens_link(media: MediaType, score: u8, entry: &Entry) -> bool {
    score >= 3 && (media != MediaType::WebLink || entry.web)
}

/// Guesses from the program name. Only an image from an older builder needs this.
fn container_affinity(media: MediaType, verb: IntentVerb, entry: &Entry) -> u8 {
    let prog = entry.program().to_ascii_lowercase();
    let label = entry.label.to_ascii_lowercase();
    let is_browser = prog.contains("chrome")
        || prog.contains("chromium")
        || prog.contains("firefox")
        || prog.contains("web")
        || label.contains("chrome")
        || label.contains("browser");
    let is_audio = prog.contains("audacious")
        || prog.contains("mpv")
        || prog.contains("vlc")
        || label.contains("audio")
        || label.contains("music");
    let is_video = prog.contains("mpv")
        || prog.contains("vlc")
        || prog.contains("ffplay")
        || is_browser;
    let is_image = prog.contains("gimp")
        || prog.contains("feh")
        || prog.contains("eog")
        || prog.contains("loupe")
        || prog.contains("imv")
        || is_browser;
    let is_pdf = prog.contains("evince")
        || prog.contains("zathura")
        || prog.contains("okular")
        || is_browser;
    let is_editor = prog.contains("code")
        || prog.contains("vim")
        || prog.contains("nvim")
        || prog.contains("gedit")
        || prog.contains("kate");
    let is_file_manager = prog.contains("ranger")
        || prog.contains("mc")
        || prog.contains("yazi")
        || prog.contains("lf")
        || prog.contains("vifm")
        || prog.contains("nautilus")
        || prog.contains("dolphin")
        || prog.contains("thunar")
        || label.contains("file manager")
        || label.contains("ranger");

    if verb == IntentVerb::Edit && is_editor {
        return 3;
    }
    match media {
        MediaType::Directory if is_file_manager => 3,
        MediaType::Directory if is_browser => 2,
        MediaType::Html | MediaType::WebLink if is_browser => 3,
        MediaType::Pdf if is_pdf => 3,
        m if m.is_audio() && is_audio => 3,
        m if m.is_audio() && is_browser => 2,
        m if m.is_video() && is_video => 3,
        m if m.is_image() && is_image => 2,
        MediaType::SourceCode | MediaType::PlainText | MediaType::Markdown if is_editor => 2,
        _ => 1,
    }
}

/// Sanitizes a host path into a workspace-safe relative path `open/<name>` for `CRWS0001`.
/// Guarantees a leading ASCII alphanumeric character (matching `launch.sh`) and preserves
/// valid file extensions even when truncating long filenames to `MAX_OPEN_FILENAME_LEN`.
pub fn sanitize_open_filename(path: &str) -> Result<String, &'static str> {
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

    let mut stem = String::with_capacity(raw_stem.len().min(MAX_OPEN_FILENAME_LEN));
    for ch in raw_stem.chars() {
        if ch.is_ascii_alphanumeric() || matches!(ch, '.' | '_' | '-') {
            stem.push(ch);
        } else {
            stem.push('_');
        }
    }
    while stem.starts_with('.') {
        stem.remove(0);
    }
    if stem.is_empty() {
        stem.push_str("file");
    } else if !stem.as_bytes()[0].is_ascii_alphanumeric() {
        stem.insert_str(0, "f_");
    }

    let safe = if let Some(ext) = ext_suffix {
        let ext_budget = ext.len() + 1; // '.' + ext
        let stem_max = MAX_OPEN_FILENAME_LEN.saturating_sub(ext_budget).max(1);
        if stem.len() > stem_max {
            stem.truncate(stem_max);
        }
        while stem.ends_with('.') && stem.len() > 1 {
            stem.pop();
        }
        format!("{stem}.{ext}")
    } else {
        if stem.len() > MAX_OPEN_FILENAME_LEN {
            stem.truncate(MAX_OPEN_FILENAME_LEN);
        }
        stem
    };

    if safe.is_empty() || safe == "." || safe == ".." {
        return Err("sanitized filename is empty");
    }
    Ok(format!("open/{safe}"))
}

/// Produces a clean, human-readable native metadata preview for binary, image, media,
/// and archive files (never garbled lossy UTF-8).
pub fn describe_binary_preview(path: &str, media: MediaType, total_size: u64, head: &[u8]) -> String {
    let mut out = format!(
        "File: {path}\nType: {} ({})\nSize: {total_size} bytes\n",
        media.mime(),
        media.category()
    );
    match media {
        MediaType::ImagePng => {
            if head.len() >= 24 && head.starts_with(b"\x89PNG\r\n\x1a\n") && &head[12..16] == b"IHDR"
            {
                let w = u32::from_be_bytes([head[16], head[17], head[18], head[19]]);
                let h = u32::from_be_bytes([head[20], head[21], head[22], head[23]]);
                let depth = head.get(24).copied().unwrap_or(0);
                let color = head.get(25).copied().unwrap_or(0);
                out.push_str(&format!(
                    "PNG IHDR: {w} x {h} px, bit_depth={depth}, color_type={color}\n"
                ));
            }
        }
        MediaType::ImageBmp => {
            if head.len() >= 26 && head.starts_with(b"BM") {
                let w = i32::from_le_bytes([head[18], head[19], head[20], head[21]]);
                let h = i32::from_le_bytes([head[22], head[23], head[24], head[25]]).abs();
                out.push_str(&format!("BMP DIB: {w} x {h} px\n"));
            }
        }
        MediaType::ImageJpeg => {
            if let Some((w, h)) = parse_jpeg_dimensions(head) {
                out.push_str(&format!("JPEG SOF: {w} x {h} px\n"));
            }
        }
        MediaType::ElfBinary => {
            if head.len() >= 20 && head.starts_with(b"\x7fELF") {
                let class = if head[4] == 2 { "ELF64" } else { "ELF32" };
                let machine = u16::from_le_bytes([head[18], head[19]]);
                out.push_str(&format!("ELF Header: {class}, e_machine={machine:#x}\n"));
            }
        }
        MediaType::Pdf => {
            if let Some(first_line) = head.split(|&b| b == b'\n' || b == b'\r').next()
                && let Ok(hdr) = core::str::from_utf8(first_line)
            {
                out.push_str(&format!("PDF Header: {hdr}\n"));
            }
        }
        MediaType::VideoMp4 => {
            if head.len() >= 12 && &head[4..8] == b"ftyp" {
                let brand = core::str::from_utf8(&head[8..12]).unwrap_or("????");
                out.push_str(&format!("ISO BMFF ftyp brand: '{brand}'\n"));
            }
        }
        _ => {}
    }
    let dump_len = head.len().min(128);
    if dump_len > 0 {
        out.push_str("\nHeader Hex:\n");
        for (row_idx, chunk) in head[..dump_len].chunks(16).enumerate() {
            out.push_str(&format!("{:04x}: ", row_idx * 16));
            for b in chunk {
                out.push_str(&format!("{b:02x} "));
            }
            for _ in chunk.len()..16 {
                out.push_str("   ");
            }
            out.push('|');
            for &b in chunk {
                let ch = if (0x20..0x7f).contains(&b) {
                    b as char
                } else {
                    '.'
                };
                out.push(ch);
            }
            out.push_str("|\n");
        }
    }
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

fn extension_lowercase(path: &str) -> Option<String> {
    let base = path.trim().trim_end_matches('/').rsplit(['/', ':']).next()?;
    let (_, ext) = base.rsplit_once('.')?;
    if ext.is_empty() || ext.len() > 16 {
        return None;
    }
    Some(ext.to_ascii_lowercase())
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
        Self { name: Some(name.into()), until_ns: None }
    }

    pub fn address() -> Self {
        Self { name: None, until_ns: None }
    }

    /// The guest runs again. Before this moment its programs stand still and have no GPU.
    pub fn wake(&mut self, now_ns: u64) {
        self.until_ns.get_or_insert(now_ns.saturating_add(KEPT_OPEN_NS));
    }

    pub fn is_awake(&self) -> bool {
        self.until_ns.is_some()
    }

    pub fn is_lost(&self, now_ns: u64) -> bool {
        self.until_ns.is_some_and(|until| now_ns >= until)
    }

    pub fn lost_text(&self, program: &str) -> String {
        let (what, again) = match &self.name {
            Some(name) => (name.as_str(), "file"),
            None => ("the address", "address"),
        };
        format!("{program} came back as you left it and cannot open {what}. Quit it, then open the {again} again.")
    }
}
