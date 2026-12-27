//! Programs that a person keeps in the dock.
use crate::linux_app::Entry;
use crate::system_config::{BootApp, container_key_eq};
use alloc::{string::String, vec::Vec};

pub const MAX_DOCK_ITEMS: usize = 32;

// Dock of a new installation.
const FIRST: [&str; 4] = [
    "builtin:files",
    "builtin:chat",
    "builtin:installer",
    "builtin:triage",
];

// Dock of a settings file without a line for it. Such a file is older than `FIRST`.
const EARLIER: [&str; 3] = ["builtin:files", "builtin:chat", "builtin:models"];

struct StackToken {
    buf: [u8; 160],
    len: usize,
}

impl StackToken {
    const fn new() -> Self {
        Self {
            buf: [0; 160],
            len: 0,
        }
    }

    fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }
}

impl core::fmt::Write for StackToken {
    fn write_str(&mut self, s: &str) -> core::fmt::Result {
        let bytes = s.as_bytes();
        let end = self.len.checked_add(bytes.len()).ok_or(core::fmt::Error)?;
        if end > self.buf.len() {
            return Err(core::fmt::Error);
        }
        self.buf[self.len..end].copy_from_slice(bytes);
        self.len = end;
        Ok(())
    }
}

enum EncodedApp {
    Stack(StackToken),
    Heap(String),
}

impl EncodedApp {
    fn encode(app: &BootApp) -> Result<Self, &'static str> {
        let mut stack = StackToken::new();
        match app.write_encoded(&mut stack) {
            Ok(()) => Ok(Self::Stack(stack)),
            Err("format error") => Ok(Self::Heap(app.encode()?)),
            Err(err) => Err(err),
        }
    }

    fn as_str(&self) -> &str {
        match self {
            Self::Stack(stack) => stack.as_str(),
            Self::Heap(heap) => heap.as_str(),
        }
    }
}

/// The programs in their order. Each one is a [`BootApp`] in its text form. An entry of a newer
/// version and an entry of a program that is not installed stay in the list, and no icon shows them.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct DockItems(Kept);

#[derive(Clone, Debug, Default, PartialEq, Eq)]
enum Kept {
    #[default]
    First,
    Earlier,
    Changed(Vec<String>),
}

impl DockItems {
    /// Dock of a new installation.
    pub const fn first() -> Self {
        Self(Kept::First)
    }

    /// Dock of a settings file without a line for it.
    pub const fn earlier() -> Self {
        Self(Kept::Earlier)
    }

    /// Reads the value of the settings file. An empty value is a dock without programs.
    pub fn parse(value: &str) -> Self {
        let mut items: Vec<String> = Vec::new();
        for item in value
            .split(',')
            .map(str::trim)
            .filter(|item| !item.is_empty())
        {
            if !items.iter().any(|kept| kept == item) {
                items.push(String::from(item));
            }
        }
        let mut dock = Self::first();
        dock.set(items);
        dock
    }

    /// Visits each raw item string in order with zero allocations.
    pub fn visit_items(&self, mut f: impl FnMut(&str)) {
        match &self.0 {
            Kept::First => {
                for &item in &FIRST {
                    f(item);
                }
            }
            Kept::Earlier => {
                for &item in &EARLIER {
                    f(item);
                }
            }
            Kept::Changed(items) => {
                for item in items {
                    f(item.as_str());
                }
            }
        }
    }

    /// Writes the settings-file value directly into `out` (after clearing it). Returns `false` when `earlier`.
    pub fn write_encoded_into(&self, out: &mut String) -> bool {
        out.clear();
        if self.0 == Kept::Earlier {
            return false;
        }
        let mut first = true;
        self.visit_items(|item| {
            if !first {
                out.push(',');
            }
            first = false;
            out.push_str(item);
        });
        true
    }

    /// Value for the settings file. The earlier dock needs none, so its file stays as it is.
    pub fn encode(&self) -> Option<String> {
        if self.0 == Kept::Earlier {
            return None;
        }
        let mut cap = 0usize;
        let mut count = 0usize;
        self.visit_items(|item| {
            cap += item.len();
            count += 1;
        });
        let mut out = String::with_capacity(cap + count.saturating_sub(1));
        self.write_encoded_into(&mut out);
        Some(out)
    }

    fn item_count(&self) -> usize {
        match &self.0 {
            Kept::First => FIRST.len(),
            Kept::Earlier => EARLIER.len(),
            Kept::Changed(items) => items.len(),
        }
    }

    fn position_of(&self, target: &str) -> Option<usize> {
        match &self.0 {
            Kept::First => FIRST.iter().position(|&item| item == target),
            Kept::Earlier => EARLIER.iter().position(|&item| item == target),
            Kept::Changed(items) => items.iter().position(|item| item == target),
        }
    }

    fn items_mut(&mut self) -> &mut Vec<String> {
        let seed: Option<&[&str]> = match &self.0 {
            Kept::First => Some(&FIRST[..]),
            Kept::Earlier => Some(&EARLIER[..]),
            Kept::Changed(_) => None,
        };
        if let Some(slice) = seed {
            let mut owned = Vec::with_capacity(slice.len());
            for &s in slice {
                owned.push(String::from(s));
            }
            self.0 = Kept::Changed(owned);
        }
        match &mut self.0 {
            Kept::Changed(items) => items,
            _ => unreachable!(),
        }
    }

    fn normalize(&mut self) {
        if let Kept::Changed(items) = &self.0 {
            if *items == FIRST {
                self.0 = Kept::First;
            } else if *items == EARLIER {
                self.0 = Kept::Earlier;
            }
        }
    }

    fn set(&mut self, items: Vec<String>) {
        self.0 = if items == FIRST {
            Kept::First
        } else if items == EARLIER {
            Kept::Earlier
        } else {
            Kept::Changed(items)
        };
    }

    /// Visits every known [`BootApp`] in order without intermediate string list allocations.
    pub fn visit_programs(&self, mut f: impl FnMut(BootApp)) {
        self.visit_items(|item| {
            if let Ok(app) = BootApp::parse(item) {
                f(app);
            }
        });
    }

    /// Populates `out` (after clearing it) with the known programs in order, reusing `out`'s buffer.
    pub fn programs_into(&self, out: &mut Vec<BootApp>) {
        out.clear();
        self.visit_programs(|app| out.push(app));
    }

    /// Programs that this version knows.
    pub fn programs(&self) -> Vec<BootApp> {
        let mut out = Vec::with_capacity(self.item_count());
        self.programs_into(&mut out);
        out
    }

    pub fn contains(&self, app: &BootApp) -> bool {
        EncodedApp::encode(app).is_ok_and(|token| self.position_of(token.as_str()).is_some())
    }

    /// Adds a program after the last one, or removes it.
    pub fn keep(&mut self, app: &BootApp, keep: bool) -> Result<(), &'static str> {
        let token = EncodedApp::encode(app)?;
        let item = token.as_str();
        match (self.position_of(item), keep) {
            (Some(place), false) => {
                self.items_mut().remove(place);
                self.normalize();
            }
            (None, true) if self.item_count() >= MAX_DOCK_ITEMS => return Err("The dock is full"),
            (None, true) => {
                let s = String::from(item);
                self.items_mut().push(s);
                self.normalize();
            }
            _ => {}
        }
        Ok(())
    }

    /// Moves a program to the place of another one. The programs between them close the gap.
    pub fn move_to(&mut self, app: &BootApp, onto: &BootApp) {
        let (Ok(app_token), Ok(onto_token)) = (EncodedApp::encode(app), EncodedApp::encode(onto))
        else {
            return;
        };
        let (Some(from), Some(to)) = (
            self.position_of(app_token.as_str()),
            self.position_of(onto_token.as_str()),
        ) else {
            return;
        };
        if from == to {
            return;
        }
        let items = self.items_mut();
        if from < to {
            items[from..=to].rotate_left(1);
        } else {
            items[to..=from].rotate_right(1);
        }
        self.normalize();
    }

    /// Follows a program whose identity changed.
    pub fn rename(&mut self, old: &BootApp, new: &BootApp) -> Result<(), &'static str> {
        if self.contains(old) && !self.contains(new) {
            self.keep(new, true)?;
            self.move_to(new, old);
        }
        self.keep(old, false)
    }
}

/// Catalog entry with this identity.
pub fn catalog_index(catalog: &[Entry], key: &str) -> Option<usize> {
    catalog
        .iter()
        .position(|entry| container_key_eq(entry, key))
}
