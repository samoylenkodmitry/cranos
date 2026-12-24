//! The start of a program from the stored container of its image.
//!
//! The stored container is the copy of a started Linux without a program and without a home. The
//! desktop injects one page with the name of the program and its rights. Everything else goes through
//! the inbox of the guest: `cranos_snap_wait` takes these items before the program starts. An item is
//! a file for `/work/open`, or it has the name [`VALUES`] and holds values of the start script.
//! `start_items.h` is the guest side.

use alloc::{
    collections::VecDeque,
    format,
    string::{String, ToString},
    vec::Vec,
};
use core::fmt;

use crate::linux_app::{Entry, is_safe_open_rel};
use crate::render::Backend;

/// The guest asks for start items with this bit. The inbox of a running program has the other bits.
pub const INBOX_START: u64 = 8;
/// The item with the values of the start script, each one as `NAME=value` and a zero byte.
pub const VALUES: &str = "@start";
/// A wake helper sets this bit in the `flags` of its page when it takes start items.
pub const PAGE_TAKES_ITEMS: u32 = 1;

/// Why a program starts with a new Linux instead of the stored container of its image.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Cold {
    OwnCard,
    Renderer,
    VideoEncoder,
    Headset,
    UnknownImage,
    OtherSize,
    NotStored,
    OldHelper,
    NoProcessors,
    KeptMemoryFailed,
    Windows,
}

impl fmt::Display for Cold {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::OwnCard => "it has a graphics card of its own",
            Self::Renderer => "it uses a test renderer",
            Self::VideoEncoder => "it uses the video encoder",
            Self::Headset => "it uses the headset",
            Self::UnknownImage => "its image has no identity",
            Self::OtherSize => "it has a memory or processor size of its own",
            Self::NotStored => "its image has no stored container that fits",
            Self::OldHelper => "the stored container cannot take its start data",
            Self::NoProcessors => "no processor slot is free for the stored container",
            Self::KeptMemoryFailed => "its kept memory did not get the graphics card back",
            Self::Windows => "Windows has no stored container yet",
        })
    }
}

/// Decides from the settings of a program if the stored container of its image fits. `own_size` is
/// true for a size other than the one of stored containers.
pub fn why_cold(entry: &Entry, image_known: bool, own_size: bool) -> Option<Cold> {
    match entry.render {
        Some(Backend::DirectGpu) => return Some(Cold::OwnCard),
        Some(Backend::Reference | Backend::Hardware) => return Some(Cold::Renderer),
        Some(Backend::Venus) | None => {}
    }
    if entry.vrbus || entry.vr_grant.is_some() || entry.openvr.is_some() {
        Some(Cold::Headset)
    } else if entry.nvenc {
        Some(Cold::VideoEncoder)
    } else if !image_known {
        Some(Cold::UnknownImage)
    } else if own_size {
        Some(Cold::OtherSize)
    } else {
        None
    }
}

/// The start data of one guest. The guest reads the first item and removes it with its last byte.
#[derive(Debug, Default)]
pub struct StartItems(VecDeque<(String, Vec<u8>)>);

impl StartItems {
    /// `file` has the path `open/<name>` and the content.
    pub fn new(entry: &Entry, file: Option<(&str, &[u8])>) -> Self {
        let mut items = VecDeque::new();
        let mut values = entry.start_values();
        if let Some((path, bytes)) = file.filter(|(path, _)| is_safe_open_rel(path)) {
            items.push_back((path["open/".len()..].to_string(), bytes.to_vec()));
            values.push(("CRANOS_OPEN_FILE", format!("/work/{path}")));
        }
        if !values.is_empty() {
            let block = values.iter().flat_map(|(name, value)| format!("{name}={value}\0").into_bytes());
            items.push_back((VALUES.to_string(), block.collect()));
        }
        Self(items)
    }

    /// Returns the name and the length of the first item.
    pub fn first(&self) -> Option<(&str, u32)> {
        let (name, bytes) = self.0.front()?;
        Some((name, bytes.len() as u32))
    }

    /// Returns a part of the first item. The end of the item removes it. `offset` is `usize::MAX`
    /// when the guest cannot use it.
    pub fn read(&mut self, offset: usize, max: usize) -> Option<Vec<u8>> {
        let (_, bytes) = self.0.front()?;
        let end = offset.saturating_add(max).min(bytes.len());
        let part = bytes.get(offset..end).unwrap_or_default().to_vec();
        if end == bytes.len() {
            self.0.pop_front();
        }
        Some(part)
    }

    pub fn is_empty(&self) -> bool {
        self.0.is_empty()
    }
}
