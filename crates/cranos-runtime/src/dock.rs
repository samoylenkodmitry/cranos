//! Programs that a person keeps in the dock.
use crate::linux_app::Entry;
use crate::system_config::{BootApp, container_key};
use alloc::{string::String, vec::Vec};

pub const MAX_DOCK_ITEMS: usize = 32;

/// Dock of a new installation.
const FIRST: [&str; 4] = ["builtin:files", "builtin:chat", "builtin:installer", "builtin:triage"];

/// Dock of a settings file without a line for it. Such a file is older than `FIRST`.
const EARLIER: [&str; 3] = ["builtin:files", "builtin:chat", "builtin:models"];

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
        for item in value.split(',').map(str::trim).filter(|item| !item.is_empty()) {
            if !items.iter().any(|kept| kept == item) {
                items.push(String::from(item));
            }
        }
        let mut dock = Self::first();
        dock.set(items);
        dock
    }

    /// Value for the settings file. The earlier dock needs none, so its file stays as it is.
    pub fn encode(&self) -> Option<String> {
        (self.0 != Kept::Earlier).then(|| self.items().join(","))
    }

    fn items(&self) -> Vec<String> {
        match &self.0 {
            Kept::First => FIRST.map(String::from).to_vec(),
            Kept::Earlier => EARLIER.map(String::from).to_vec(),
            Kept::Changed(items) => items.clone(),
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

    /// Programs that this version knows.
    pub fn programs(&self) -> Vec<BootApp> {
        self.items().iter().filter_map(|item| BootApp::parse(item).ok()).collect()
    }

    pub fn contains(&self, app: &BootApp) -> bool {
        self.programs().contains(app)
    }

    /// Adds a program after the last one, or removes it.
    pub fn keep(&mut self, app: &BootApp, keep: bool) -> Result<(), &'static str> {
        let (mut items, item) = (self.items(), app.encode()?);
        match (items.iter().position(|kept| *kept == item), keep) {
            (Some(place), false) => {
                items.remove(place);
            }
            (None, true) if items.len() >= MAX_DOCK_ITEMS => return Err("The dock is full"),
            (None, true) => items.push(item),
            _ => {}
        }
        self.set(items);
        Ok(())
    }

    /// Moves a program to the place of another one. The programs between them close the gap.
    pub fn move_to(&mut self, app: &BootApp, onto: &BootApp) {
        let mut items = self.items();
        let place = |app: &BootApp| {
            let item = app.encode().ok()?;
            items.iter().position(|kept| *kept == item)
        };
        if let (Some(from), Some(to)) = (place(app), place(onto)) {
            let item = items.remove(from);
            items.insert(to, item);
            self.set(items);
        }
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
    catalog.iter().position(|entry| container_key(entry) == key)
}
