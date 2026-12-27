//! Place of a file on a volume of `storage-service`.

use alloc::{string::String, vec::Vec};

use super::{Fault, rules};
use crate::vfs_bridge::{MAX_VFS_PATH_BYTES, STATUS_EACCES, map_guest_vfs_path};
use crate::volume_path::volume_kind;

/// A file or a folder. The path starts at the root of the volume.
#[derive(Clone, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct Place {
    vol: String,
    // `/` or `/a/b`.
    path: String,
}

impl Place {
    pub fn root(vol: &str) -> Self {
        Self {
            vol: vol.into(),
            path: "/".into(),
        }
    }

    pub(super) fn with_segments<'a>(
        vol: &str,
        segments: impl IntoIterator<Item = &'a str>,
    ) -> Self {
        let mut iter = segments.into_iter().filter(|s| !s.is_empty());
        let Some(first) = iter.next() else {
            return Self::root(vol);
        };
        let mut path = String::with_capacity(64);
        path.push('/');
        path.push_str(first);
        for seg in iter {
            path.push('/');
            path.push_str(seg);
        }
        Self {
            vol: String::from(vol),
            path,
        }
    }

    /// Reads a path of the Files window, like `vol0:/home` or `/ntfs0/Users`.
    ///
    /// The path has to name one entry. A path with another reading, like one that ends in a space,
    /// is an error, because a change could then meet another file.
    pub fn parse(shown: &str) -> Result<Self, String> {
        let (vol, rest) = match shown.split_once(":/") {
            Some((vol, rest)) if !vol.contains('/') => (vol, rest),
            _ => {
                let path = shown.strip_prefix('/').ok_or_else(|| {
                    let mut msg = String::with_capacity(shown.len() + 14);
                    msg.push_str(shown);
                    msg.push_str(" is not a path");
                    msg
                })?;
                path.split_once('/').unwrap_or((path, ""))
            }
        };
        let mut path_len = 0usize;
        for name in rest.split('/').filter(|name| !name.is_empty()) {
            path_len += 1 + name.len();
        }
        let mut path = String::with_capacity(path_len.max(1));
        if path_len == 0 {
            path.push('/');
        } else {
            for name in rest.split('/').filter(|name| !name.is_empty()) {
                path.push('/');
                path.push_str(name);
            }
        }
        let place = Self {
            vol: String::from(vol),
            path,
        };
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
        if self.is_root() {
            &self.vol
        } else {
            &self.path[self.path.rfind('/').map_or(0, |at| at + 1)..]
        }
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
        Self {
            vol: self.vol.clone(),
            path: self.path[..end].into(),
        }
    }

    pub fn child(&self, name: &str) -> Self {
        let base = self.path.trim_end_matches('/');
        let mut path = String::with_capacity(base.len() + 1 + name.len());
        path.push_str(base);
        path.push('/');
        path.push_str(name);
        Self {
            vol: self.vol.clone(),
            path,
        }
    }

    /// True when `other` is this entry or lies below it. Windows volumes ignore the case of letters,
    /// so this test ignores it everywhere.
    pub fn holds(&self, other: &Self) -> bool {
        self.vol == other.vol && {
            let mut names = other.names();
            self.names().all(|name| {
                names
                    .next()
                    .is_some_and(|other| other.eq_ignore_ascii_case(name))
            })
        }
    }

    /// Writes the Files window representation (`vol0:/...` or `/ntfs0/...`) into `out` after clearing it.
    pub fn shown_into(&self, out: &mut String) {
        out.clear();
        let linux =
            self.vol.strip_prefix("vol").is_some_and(|number| {
                !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit())
            }) || self.vol == "vol";
        let need = self.vol.len() + 1 + self.path.len();
        if out.capacity() < need {
            out.reserve(need - out.capacity());
        }
        if linux {
            out.push_str(&self.vol);
            out.push(':');
            out.push_str(&self.path);
        } else {
            out.push('/');
            out.push_str(&self.vol);
            out.push_str(&self.path);
        }
    }

    /// Path in the form of the Files window.
    pub fn shown(&self) -> String {
        let mut out = String::with_capacity(self.vol.len() + 1 + self.path.len());
        self.shown_into(&mut out);
        out
    }

    fn full_path_stack<'a>(
        &self,
        trim_trailing_slash: bool,
        buf: &'a mut [u8; MAX_VFS_PATH_BYTES],
    ) -> Option<&'a str> {
        let path = if trim_trailing_slash {
            self.path.trim_end_matches('/')
        } else {
            self.path.as_str()
        };
        let total = 1 + self.vol.len() + path.len();
        if total > MAX_VFS_PATH_BYTES {
            return None;
        }
        buf[0] = b'/';
        buf[1..1 + self.vol.len()].copy_from_slice(self.vol.as_bytes());
        buf[1 + self.vol.len()..total].copy_from_slice(path.as_bytes());
        core::str::from_utf8(&buf[..total]).ok()
    }

    fn too_long_fault(&self) -> Fault {
        let mut msg = String::with_capacity(self.name().len() + 48);
        msg.push_str("The path of ");
        msg.push_str(self.name());
        msg.push_str(" is too long. CranOS reads ");
        crate::openai_sse::push_u64_dec(&mut msg, MAX_VFS_PATH_BYTES as u64);
        msg.push_str(" bytes.");
        Fault::Refused(msg)
    }

    fn secret_fault(&self) -> Fault {
        let mut msg = String::with_capacity(self.name().len() + 26);
        msg.push_str(self.name());
        msg.push_str(" holds a secret of CranOS");
        Fault::Refused(msg)
    }

    /// Checks that CranOS can name this entry and that it is no secret of CranOS.
    pub fn check(&self) -> Result<(), Fault> {
        let mut buf = [0u8; MAX_VFS_PATH_BYTES];
        let Some(full) = self.full_path_stack(false, &mut buf) else {
            return Err(self.too_long_fault());
        };
        let target = match map_guest_vfs_path(full) {
            Ok(target) => target.service_path(),
            Err(STATUS_EACCES) => return Err(self.secret_fault()),
            Err(_) => None,
        };
        // The service does not hold the memory, the boot volume, the volume of CranOS and a disc image.
        if target.is_none() && matches!(volume_kind(full), Some("ram" | "esp" | "data" | "iso")) {
            return Err(Fault::Refused(rules::closed_place(&self.vol).into()));
        }
        let same = target.is_some_and(|(vol, path)| {
            vol == self.vol && path.trim_end_matches('/') == self.path.trim_end_matches('/')
        });
        let last = self.path.chars().next_back();
        if same && !last.is_some_and(char::is_whitespace) {
            Ok(())
        } else {
            let mut msg = String::with_capacity(self.name().len() + 24);
            msg.push_str("CranOS cannot change ");
            msg.push_str(self.name());
            Err(Fault::Refused(msg))
        }
    }

    // Refuses a secret of CranOS inside a folder that a person copies.
    pub(super) fn check_secret(&self) -> Result<(), Fault> {
        let mut buf = [0u8; MAX_VFS_PATH_BYTES];
        let Some(full) = self.full_path_stack(false, &mut buf) else {
            return Ok(());
        };
        match map_guest_vfs_path(full) {
            Err(STATUS_EACCES) => Err(self.secret_fault()),
            _ => Ok(()),
        }
    }

    pub(super) fn request_path_stack<'a>(
        &self,
        buf: &'a mut [u8; MAX_VFS_PATH_BYTES],
    ) -> Result<(&'a [u8], u32), Fault> {
        let base = self.vol.len() + 1;
        let path = self.path.trim_end_matches('/');
        let total = base + path.len();
        if total > MAX_VFS_PATH_BYTES {
            return Err(self.too_long_fault());
        }
        buf[0] = b'/';
        buf[1..base].copy_from_slice(self.vol.as_bytes());
        buf[base..total].copy_from_slice(path.as_bytes());
        Ok((&buf[..total], base as u32))
    }

    /// Writes the canonical service request path (`/vol/trimmed`) into `out` after clearing it,
    /// returning the volume prefix length with zero heap allocations when capacity fits.
    pub fn request_path_into(&self, out: &mut Vec<u8>) -> Result<u32, Fault> {
        out.clear();
        self.write_request_path(out)
    }

    pub(super) fn write_request_path(&self, out: &mut Vec<u8>) -> Result<u32, Fault> {
        let base = self.vol.len() + 1;
        let path = self.path.trim_end_matches('/');
        if base + path.len() > MAX_VFS_PATH_BYTES {
            return Err(self.too_long_fault());
        }
        out.push(b'/');
        out.extend_from_slice(self.vol.as_bytes());
        out.extend_from_slice(path.as_bytes());
        Ok(base as u32)
    }

    pub(super) fn request_path_len(&self) -> usize {
        1 + self.vol.len() + self.path.trim_end_matches('/').len()
    }

    // The path for `storage-service` and the length of its volume part. The service follows no link
    // after this part.
    pub(super) fn request_path(&self) -> Result<(Vec<u8>, u32), Fault> {
        let mut out = Vec::with_capacity(self.request_path_len());
        let base = self.write_request_path(&mut out)?;
        Ok((out, base))
    }
}
