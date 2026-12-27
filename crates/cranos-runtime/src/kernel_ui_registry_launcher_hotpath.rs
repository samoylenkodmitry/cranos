#![forbid(unsafe_code)]

use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;

use crate::kernel_vr_drv_build_desk_hotpath::assign_str_reusing_capacity;

const INLINE_CAP_ITER_MAX: usize = 64;

/// Bounded inline storage for small fixed-cap collections that spills to a `Vec` only past `N`.
pub struct StackOrSpillList<T, const N: usize> {
    inline: [Option<T>; N],
    inline_len: usize,
    spill: Vec<T>,
}

impl<T, const N: usize> Default for StackOrSpillList<T, N> {
    #[inline]
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const N: usize> StackOrSpillList<T, N> {
    /// Creates an empty list with zero heap allocation.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [const { None }; N],
            inline_len: 0,
            spill: Vec::new(),
        }
    }

    /// Appends `value`, storing inline while `len < N` and spilling to the heap only if exceeded.
    #[inline]
    pub fn push(&mut self, value: T) {
        if self.spill.is_empty() && self.inline_len < N {
            self.inline[self.inline_len] = Some(value);
            self.inline_len += 1;
        } else {
            self.spill.push(value);
        }
    }

    /// Total number of stored elements.
    #[inline]
    pub fn len(&self) -> usize {
        self.inline_len + self.spill.len()
    }

    /// Returns `true` when no elements are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.inline_len == 0 && self.spill.is_empty()
    }

    /// Drains every element in FIFO order into `visit` without copying the inline backing array.
    #[inline]
    pub fn drain_each(&mut self, mut visit: impl FnMut(T)) {
        let len = self.inline_len;
        self.inline_len = 0;
        for slot in &mut self.inline[..len] {
            if let Some(item) = slot.take() {
                visit(item);
            }
        }
        if !self.spill.is_empty() {
            for item in self.spill.drain(..) {
                visit(item);
            }
        }
    }
}

/// Consuming iterator over [`StackOrSpillList`].
pub struct StackOrSpillIntoIter<T, const N: usize> {
    inline: [Option<T>; N],
    inline_idx: usize,
    inline_len: usize,
    spill: alloc::vec::IntoIter<T>,
}

impl<T, const N: usize> Iterator for StackOrSpillIntoIter<T, N> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<Self::Item> {
        while self.inline_idx < self.inline_len {
            let idx = self.inline_idx;
            self.inline_idx += 1;
            if let Some(item) = self.inline[idx].take() {
                return Some(item);
            }
        }
        self.spill.next()
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        let rem = self.inline_len.saturating_sub(self.inline_idx) + self.spill.len();
        (rem, Some(rem))
    }
}

impl<T, const N: usize> ExactSizeIterator for StackOrSpillIntoIter<T, N> {}

impl<T, const N: usize> IntoIterator for StackOrSpillList<T, N> {
    type Item = T;
    type IntoIter = StackOrSpillIntoIter<T, N>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        StackOrSpillIntoIter {
            inline: self.inline,
            inline_idx: 0,
            inline_len: self.inline_len,
            spill: self.spill.into_iter(),
        }
    }
}

/// Lowercased file extension stored inline up to 16 bytes, spilling to `String` only when longer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompactCaptureExt {
    /// Stack-resident lowercased ASCII/UTF-8 extension.
    Inline {
        /// Bytes holding the extension in `[0..len as usize]`.
        buf: [u8; 16],
        /// Valid byte count inside `buf`.
        len: u8,
    },
    /// Heap fallback for unusually long extensions exceeding 16 bytes.
    Spill(String),
}

impl CompactCaptureExt {
    /// Extracts and ASCII-lowercases the extension from `file_name` (or `fallback` when absent),
    /// matching [`crate::kernel_apps_bridge_hotpath::write_lowercase_ext_into`] byte-for-byte with
    /// zero heap allocation for extensions `<= 16` bytes.
    #[inline]
    pub fn from_filename(file_name: &str, fallback: &str) -> Self {
        let raw = match file_name.rsplit_once('.') {
            Some((_, ext)) => ext,
            None => return Self::from_literal(fallback),
        };
        if raw.len() <= 16 && raw.is_ascii() {
            let mut buf = [0u8; 16];
            let mut i = 0usize;
            for &b in raw.as_bytes() {
                buf[i] = b.to_ascii_lowercase();
                i += 1;
            }
            return Self::Inline { buf, len: i as u8 };
        }
        let mut s = String::with_capacity(raw.len());
        for ch in raw.chars() {
            s.push(ch.to_ascii_lowercase());
        }
        Self::Spill(s)
    }

    #[inline]
    fn from_literal(raw: &str) -> Self {
        if raw.len() <= 16 {
            let mut buf = [0u8; 16];
            buf[..raw.len()].copy_from_slice(raw.as_bytes());
            Self::Inline {
                buf,
                len: raw.len() as u8,
            }
        } else {
            Self::Spill(String::from(raw))
        }
    }

    /// Borrows the normalized extension slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        match self {
            Self::Inline { buf, len } => {
                let slice = &buf[..usize::from(*len)];
                core::str::from_utf8(slice).unwrap_or("")
            }
            Self::Spill(s) => s.as_str(),
        }
    }
}

/// Resolved metadata for finalizing a Cranpose `ContentSink` save request.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CaptureSinkSpec<'e, 'p> {
    /// Static MIME string selected from the request MIME type.
    pub mime: &'static str,
    /// Capture kind tag (`"video"`, `"cutout"`, or `"screenshot"`).
    pub kind: &'static str,
    /// Toast verb shown after saving.
    pub verb: &'static str,
    /// Effective non-empty filename prefix.
    pub prefix: &'p str,
    /// Effective non-empty file extension.
    pub ext: &'e str,
    /// Static fallback extension used when `ext` is empty.
    pub fallback_ext: &'static str,
}

/// Classifies MIME type, capture kind, toast verb, prefix, and fallback extension without allocating.
#[inline]
pub fn classify_capture_sink<'e, 'p>(
    mime: &str,
    ext: &'e str,
    prefix: &'p str,
) -> CaptureSinkSpec<'e, 'p> {
    let mime_static: &'static str = match mime {
        "image/jpeg" | "image/jpg" => "image/jpeg",
        "image/webp" => "image/webp",
        "video/mp4" => "video/mp4",
        "video/x-matroska" => "video/x-matroska",
        "" | "image/png" => "image/png",
        _ => "application/octet-stream",
    };
    let is_video = mime_static == "video/mp4"
        || mime_static == "video/x-matroska"
        || ext.eq_ignore_ascii_case("mp4")
        || ext.eq_ignore_ascii_case("mkv");
    let kind = if is_video {
        "video"
    } else if prefix == "cranshot" {
        "cutout"
    } else {
        "screenshot"
    };
    let verb = if is_video {
        "Saved recording"
    } else {
        "Saved cut"
    };
    let resolved_prefix = if prefix.is_empty() {
        "cranshot"
    } else {
        prefix
    };
    let fallback_ext = if is_video { "mp4" } else { "png" };
    let resolved_ext = if ext.is_empty() { fallback_ext } else { ext };
    CaptureSinkSpec {
        mime: mime_static,
        kind,
        verb,
        prefix: resolved_prefix,
        ext: resolved_ext,
        fallback_ext,
    }
}

/// Updates or inserts `key -> value` inside `map`, reusing existing key and value `String` buffers
/// when `key` is already present. Returns `true` only if the map contents actually changed.
#[inline]
pub fn upsert_pref_in_map(map: &mut BTreeMap<String, String>, key: &str, value: &str) -> bool {
    if let Some(existing) = map.get_mut(key) {
        if existing == value {
            return false;
        }
        assign_str_reusing_capacity(existing, value);
        true
    } else {
        map.insert(String::from(key), String::from(value));
        true
    }
}

/// Applies batched removals and upserts to `map` while reusing existing `String` capacities.
/// Returns `true` only if at least one entry was inserted, updated, or removed.
#[inline]
pub fn apply_pref_batch_in_map(
    map: &mut BTreeMap<String, String>,
    values: &BTreeMap<String, String>,
    removed: &[String],
) -> bool {
    let mut changed = false;
    for key in removed {
        if map.remove(key).is_some() {
            changed = true;
        }
    }
    for (key, value) in values {
        if upsert_pref_in_map(map, key, value) {
            changed = true;
        }
    }
    changed
}

/// Removes `key` from `map`, returning `true` only if `key` existed.
#[inline]
pub fn remove_pref_in_map(map: &mut BTreeMap<String, String>, key: &str) -> bool {
    map.remove(key).is_some()
}

/// Trims leading and trailing Unicode whitespace from an owned `String` in place with zero heap allocation.
#[inline]
pub fn trim_string_in_place(s: &mut String) {
    let trimmed_end = s.trim_end().len();
    s.truncate(trimmed_end);
    let trimmed_start = s.len().saturating_sub(s.trim_start().len());
    if trimmed_start > 0 {
        s.drain(..trimmed_start);
    }
}

/// Normalizes a raw Windows VM image path into `out` (`vol0:/cranos/` prefix when lacking `:/`).
#[inline]
pub fn normalize_win_image_path_into(out: &mut String, raw: &str) {
    out.clear();
    let trimmed = raw.trim();
    if !trimmed.contains(":/") {
        out.push_str("vol0:/cranos/");
    }
    out.push_str(trimmed);
}

/// Appends `Debug` formatting of `value` directly into `out` without `format!`.
#[inline]
pub fn append_debug_str_into(out: &mut String, value: &dyn fmt::Debug) {
    let _ = fmt::write(out, format_args!("{value:?}"));
}

/// Sorts unique image program names in place (case-sensitive ASCII/UTF-8 order) and deduplicates
/// adjacent matches without extra hash/tree maps.
#[inline]
pub fn sort_and_dedup_strings(items: &mut Vec<String>) {
    if items.len() > 1 {
        items.sort();
        items.dedup();
    }
}

/// Merges `extra_programs` (by move) into `progs`, deduplicates/sorts once, and writes `(prog, label)`
/// pairs into `out` using a caller-supplied `find_label` lookup before falling back to `fallback_label`.
#[inline]
pub fn resolve_sorted_image_program_labels(
    progs: &mut Vec<String>,
    extra_programs: impl IntoIterator<Item = String>,
    mut find_label: impl FnMut(&str) -> Option<String>,
    mut fallback_label: impl FnMut(&str) -> String,
    out: &mut Vec<(String, String)>,
) {
    progs.extend(extra_programs);
    sort_and_dedup_strings(progs);
    out.clear();
    out.reserve(progs.len());
    for prog in progs.drain(..) {
        let label = find_label(&prog).unwrap_or_else(|| fallback_label(&prog));
        out.push((prog, label));
    }
}

/// Moves items indexed by `indices` out of `pool` without cloning `T`, substituting each moved slot
/// with `make_placeholder` so ordering and count exactly match `indices`.
/// Callers must pass distinct in-bounds indices (as produced by `search_indices_into`).
#[inline]
pub fn move_indexed_items_into<T>(
    pool: &mut [T],
    indices: &[usize],
    out: &mut Vec<T>,
    mut make_placeholder: impl FnMut() -> T,
) {
    out.clear();
    out.reserve(indices.len());
    if pool.is_empty() || indices.is_empty() {
        return;
    }
    let mut stack_mask = [0u64; 4];
    let mut heap_mask: Vec<u64> = if pool.len() > INLINE_CAP_ITER_MAX * 4 {
        alloc::vec![0u64; pool.len().div_ceil(64)]
    } else {
        Vec::new()
    };
    let mask: &mut [u64] = if heap_mask.is_empty() {
        &mut stack_mask
    } else {
        &mut heap_mask
    };
    for &idx in indices {
        let Some(slot) = pool.get_mut(idx) else {
            continue;
        };
        let word = idx >> 6;
        let bit = 1u64 << (idx & 63);
        if (mask[word] & bit) != 0 {
            continue;
        }
        mask[word] |= bit;
        out.push(core::mem::replace(slot, make_placeholder()));
    }
}
