//! Keeps the image of a running guest in place.
//!
//! A guest reads its image by path, one request at a time. An install that puts a new file at this
//! path would mix the blocks of two images in the running guest.

use alloc::collections::BTreeMap;
use alloc::format;
use alloc::string::String;

pub struct ImageLeases {
    open: BTreeMap<String, usize>,
    replacing: Option<(u64, String)>,
    last_id: u64,
}

impl ImageLeases {
    pub const fn new() -> Self {
        Self { open: BTreeMap::new(), replacing: None, last_id: 0 }
    }

    /// Counts one more guest that reads `path`. Each success needs a [`Self::close`].
    pub fn open(&mut self, path: &str) -> Result<(), String> {
        if self.replacing.as_ref().is_some_and(|(_, busy)| busy == path) {
            return Err(format!("an install replaces {} now. Start the app again after it.", name(path)));
        }
        *self.open.entry(path.into()).or_default() += 1;
        Ok(())
    }

    pub fn close(&mut self, path: &str) {
        if let Some(count) = self.open.get_mut(path) {
            *count -= 1;
            if *count == 0 {
                self.open.remove(path);
            }
        }
    }

    /// Reserves `path` for one install. No guest can open the image until [`Self::end_replace`].
    pub fn replace(&mut self, path: &str) -> Result<u64, String> {
        if self.replacing.is_some() {
            return Err("another install is still running".into());
        }
        if self.open.contains_key(path) {
            return Err(format!("a running app uses {}. Close the app first.", name(path)));
        }
        self.last_id += 1;
        self.replacing = Some((self.last_id, path.into()));
        Ok(self.last_id)
    }

    /// Ends the install `id`. It changes nothing when that install has ended already.
    pub fn end_replace(&mut self, id: u64) {
        if self.is_replacing(id) {
            self.replacing = None;
        }
    }

    pub fn is_replacing(&self, id: u64) -> bool {
        self.replacing.as_ref().is_some_and(|(busy, _)| *busy == id)
    }
}

impl Default for ImageLeases {
    fn default() -> Self {
        Self::new()
    }
}

fn name(path: &str) -> &str {
    path.rsplit('/').next().unwrap_or(path)
}
