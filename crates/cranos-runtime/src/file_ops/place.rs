//! Place of a file on a volume of `storage-service`.

use alloc::{format, string::String, vec::Vec};

use super::{Fault, rules};
use crate::vfs_bridge::{MAX_VFS_PATH_BYTES, STATUS_EACCES, map_guest_vfs_path};
use crate::volume_path::volume_kind;

/// A file or a folder. The path starts at the root of the volume.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Place {
    vol: String,
    /// `/` or `/a/b`.
    path: String,
}

impl Place {
    pub fn root(vol: &str) -> Self {
        Self { vol: vol.into(), path: "/".into() }
    }

    /// Reads a path of the Files window, like `vol0:/home` or `/ntfs0/Users`.
    ///
    /// The path has to name one entry. A path with another reading, like one that ends in a space,
    /// is an error, because a change could then meet another file.
    pub fn parse(shown: &str) -> Result<Self, String> {
        let (vol, rest) = match shown.split_once(":/") {
            Some((vol, rest)) if !vol.contains('/') => (vol, rest),
            _ => {
                let path = shown.strip_prefix('/').ok_or_else(|| format!("{shown} is not a path"))?;
                path.split_once('/').unwrap_or((path, ""))
            }
        };
        let names: Vec<&str> = rest.split('/').filter(|name| !name.is_empty()).collect();
        let place = names.into_iter().fold(Self::root(vol), |folder, name| folder.child(name));
        place.check().map_err(|fault| fault.text(place.name()))?;
        Ok(place)
    }

    pub fn vol(&self) -> &str {
        &self.vol
    }

    /// Path below the root of the volume. It starts with `/`.
    pub fn path(&self) -> &str {
        &self.path
    }

    /// Last name of the path. The root has the name of its volume.
    pub fn name(&self) -> &str {
        if self.is_root() { &self.vol } else { &self.path[self.path.rfind('/').map_or(0, |at| at + 1)..] }
    }

    pub fn is_root(&self) -> bool {
        self.path == "/"
    }

    /// The names from the root to the entry.
    pub fn names(&self) -> impl Iterator<Item = &str> {
        self.path.split('/').filter(|name| !name.is_empty())
    }

    /// Folder of the entry. The root is its own parent.
    pub fn parent(&self) -> Self {
        let end = self.path.rfind('/').unwrap_or(0).max(1);
        Self { vol: self.vol.clone(), path: self.path[..end].into() }
    }

    pub fn child(&self, name: &str) -> Self {
        Self { vol: self.vol.clone(), path: format!("{}/{name}", self.path.trim_end_matches('/')) }
    }

    /// True when `other` is this entry or lies below it. Windows volumes ignore the case of letters,
    /// so this test ignores it everywhere.
    pub fn holds(&self, other: &Self) -> bool {
        self.vol == other.vol
            && {
                let mut names = other.names();
                self.names().all(|name| names.next().is_some_and(|other| other.eq_ignore_ascii_case(name)))
            }
    }

    /// Path in the form of the Files window.
    pub fn shown(&self) -> String {
        let linux = self.vol.strip_prefix("vol").is_some_and(|number| number.bytes().all(|b| b.is_ascii_digit()));
        if linux { format!("{}:{}", self.vol, self.path) } else { format!("/{}{}", self.vol, self.path) }
    }

    /// Checks that CranOS can name this entry and that it is no secret of CranOS.
    pub fn check(&self) -> Result<(), Fault> {
        let full = format!("/{}{}", self.vol, self.path);
        if full.len() > MAX_VFS_PATH_BYTES {
            return Err(Fault::Refused(format!("The path of {} is too long. CranOS reads {MAX_VFS_PATH_BYTES} bytes.", self.name())));
        }
        let target = match map_guest_vfs_path(&full) {
            Ok(target) => target.service_path(),
            Err(STATUS_EACCES) => return Err(Fault::Refused(format!("{} holds a secret of CranOS", self.name()))),
            Err(_) => None,
        };
        // The service does not hold the memory, the boot volume, the volume of CranOS and a disc image.
        if target.is_none() && matches!(volume_kind(&full), Some("ram" | "esp" | "data" | "iso")) {
            return Err(Fault::Refused(rules::closed_place(&self.vol).into()));
        }
        let same = target.is_some_and(|(vol, path)| vol == self.vol && path.trim_end_matches('/') == self.path.trim_end_matches('/'));
        let last = self.path.chars().next_back();
        if same && !last.is_some_and(char::is_whitespace) {
            Ok(())
        } else {
            Err(Fault::Refused(format!("CranOS cannot change {}", self.name())))
        }
    }

    /// Refuses a secret of CranOS inside a folder that a person copies.
    pub(super) fn check_secret(&self) -> Result<(), Fault> {
        match map_guest_vfs_path(&format!("/{}{}", self.vol, self.path)) {
            Err(STATUS_EACCES) => Err(Fault::Refused(format!("{} holds a secret of CranOS", self.name()))),
            _ => Ok(()),
        }
    }

    /// The path for `storage-service` and the length of its volume part. The service follows no link
    /// after this part.
    pub(super) fn request_path(&self) -> Result<(Vec<u8>, u32), Fault> {
        let base = self.vol.len() + 1;
        let full = format!("/{}{}", self.vol, self.path.trim_end_matches('/'));
        if full.len() > MAX_VFS_PATH_BYTES {
            return Err(Fault::Refused(format!("The path of {} is too long. CranOS reads {MAX_VFS_PATH_BYTES} bytes.", self.name())));
        }
        Ok((full.into_bytes(), base as u32))
    }
}
