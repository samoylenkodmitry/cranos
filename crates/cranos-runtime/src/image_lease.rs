//! Keeps the image of a running guest in place.
//!
//! A guest reads its image by path, one request at a time. An install that puts a new file at this
//! path would mix the blocks of two images in the running guest.

use alloc::string::String;
use alloc::vec::Vec;

pub struct ImageLeases {
    open: Vec<(String, usize)>,
    replacing: Option<(u64, String)>,
}

impl ImageLeases {
    pub const fn new() -> Self {
        Self {
            open: Vec::new(),
            replacing: None,
        }
    }

    /// Counts one more guest that reads `path`. Each success needs a [`Self::close`].
    pub fn open(&mut self, path: &str) -> Result<(), String> {
        if self
            .replacing
            .as_ref()
            .is_some_and(|(_, busy)| busy == path)
        {
            let n = name(path);
            let mut msg = String::with_capacity(56 + n.len());
            msg.push_str("an install replaces ");
            msg.push_str(n);
            msg.push_str(" now. Start the app again after it.");
            return Err(msg);
        }
        if let Some((_, count)) = self.open.iter_mut().find(|(p, _)| p == path) {
            *count += 1;
        } else {
            self.open.push((String::from(path), 1));
        }
        Ok(())
    }

    pub fn close(&mut self, path: &str) {
        if let Some(pos) = self.open.iter().position(|(p, _)| p == path) {
            self.open[pos].1 -= 1;
            if self.open[pos].1 == 0 {
                self.open.swap_remove(pos);
            }
        }
    }

    /// Reserves `path` for the install `id`. No guest can open the image until
    /// [`Self::end_replace`].
    pub fn replace(&mut self, path: &str, id: u64) -> Result<(), String> {
        if self.replacing.is_some() {
            return Err("another install is still running".into());
        }
        if self.open.iter().any(|(p, _)| p == path) {
            let n = name(path);
            let mut msg = String::with_capacity(42 + n.len());
            msg.push_str("a running app uses ");
            msg.push_str(n);
            msg.push_str(". Close the app first.");
            return Err(msg);
        }
        self.replacing = Some((id, path.into()));
        Ok(())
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
