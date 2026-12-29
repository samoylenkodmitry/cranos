use alloc::borrow::Cow;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::file_ops::downloads::{Home, Program, Row as DownloadsRow};
use cranos_runtime::intent::MediaType;
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    files_last_name, write_block_volume_id_debug_into,
};
use cranos_runtime::sticks::is_stick;
use cranos_runtime::ui_frame_hotpath::full_path_cow;
use cranos_shell::icons::FileKind;

use crate::ext4::FsDirEntry;
use crate::sync::SpinMutex;
use crate::ui::UiAction;

pub(in super::super) const SHOW_WORK_NS: u64 = 400_000_000;
pub(in super::super) const SETTLE_NS: u64 = 500_000_000;

pub(in super::super) fn open_action(path: String, is_dir: bool) -> UiAction {
    if is_dir {
        UiAction::FilesNavigate(path)
    } else {
        UiAction::FilesOpen(path)
    }
}

pub(in super::super) fn full_path(path: &str) -> Cow<'_, str> {
    full_path_cow(path, is_stick)
}

pub(in super::super) fn is_missing(path: &str) -> bool {
    let parent = crate::desktop::parent_dir(path);
    if parent.trim_end_matches('/') == path.trim_end_matches('/') {
        return false;
    }
    match crate::desktop::list_any_dir(&parent) {
        Ok(entries) => !entries.iter().any(|entry| entry.name == last_name(path)),
        Err(_) => is_missing(&parent),
    }
}

pub(in super::super) fn programs_from_catalog(
    catalog: &[cranos_runtime::linux_app::Entry],
) -> Vec<Program> {
    let mut out = Vec::with_capacity(catalog.len());
    for entry in catalog {
        let home = match (&entry.home_dir, &entry.home) {
            (Some(path), _) => Home::Folder(path.clone()),
            (None, Some(id)) => {
                let mut text = String::with_capacity(72);
                write_block_volume_id_debug_into(*id, &mut text);
                Home::Volume(text)
            }
            (None, None) => continue,
        };
        out.push(Program {
            label: entry.label.clone(),
            home,
        });
    }
    out
}

pub(in super::super) struct DownloadsCache {
    pub(in super::super) catalog: Option<Arc<[cranos_runtime::linux_app::Entry]>>,
    pub(in super::super) rows: Vec<DownloadsRow>,
    pub(in super::super) generation: u64,
}

pub(in super::super) static DOWNLOADS_CACHE: SpinMutex<DownloadsCache> =
    SpinMutex::new(DownloadsCache {
        catalog: None,
        rows: Vec::new(),
        generation: 0,
    });

pub(in super::super) fn kind_of(media: MediaType) -> FileKind {
    match media {
        MediaType::Directory => FileKind::Folder,
        MediaType::PlainText | MediaType::Markdown => FileKind::Text,
        MediaType::SourceCode => FileKind::Code,
        MediaType::Html => FileKind::Web,
        MediaType::KiwixZim => FileKind::Book,
        MediaType::GgufModel => FileKind::Model,
        MediaType::Pdf => FileKind::Document,
        MediaType::DiskImage => FileKind::Disk,
        MediaType::ElfBinary => FileKind::Program,
        MediaType::Binary => FileKind::Other,
        media if media.is_image() => FileKind::Image,
        media if media.is_video() => FileKind::Video,
        media if media.is_audio() => FileKind::Audio,
        _ => FileKind::Other,
    }
}

pub(in super::super) fn media_of(entry: &FsDirEntry) -> MediaType {
    if entry.is_dir {
        MediaType::Directory
    } else {
        MediaType::detect(&entry.name, None)
    }
}

pub(in super::super) fn last_name(path: &str) -> &str {
    files_last_name(path)
}
