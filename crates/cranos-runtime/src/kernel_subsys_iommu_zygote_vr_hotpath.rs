//! Zero-allocation hot-path helpers for core kernel subsystems:
//! `iommu`, `storage_bridge`, `model_loader`, `zygote_bridge`, `vr_menu`,
//! `vr_runtime`, `dock_ui`, and `svm_smp::direct_vfs`.

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

const DEC_DIGITS_2: &[u8; 200] = b"\
0001020304050607080910111213141516171819\
2021222324252627282930313233343536373839\
4041424344454647484950515253545556575859\
6061626364656667686970717273747576777879\
8081828384858687888990919293949596979899";

#[inline]
fn push_u64_dec(out: &mut String, mut v: u64) {
    if v < 10 {
        out.push((b'0' + v as u8) as char);
        return;
    }
    let mut buf = [0u8; 20];
    let mut pos = 20usize;
    while v >= 100 {
        let rem = ((v % 100) as usize) * 2;
        v /= 100;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    }
    if v >= 10 {
        let rem = (v as usize) * 2;
        pos -= 2;
        buf[pos] = DEC_DIGITS_2[rem];
        buf[pos + 1] = DEC_DIGITS_2[rem + 1];
    } else {
        pos -= 1;
        buf[pos] = b'0' + v as u8;
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
}

/// Appends the exact JSON object `{"<name>":<count>,...}` for `svm_smp::direct_vfs::counts_json`
/// into `out` without `core::fmt` or per-counter allocations.
pub fn write_direct_vfs_counts_json_into(out: &mut String, names: &[&str], counts: &[u64]) {
    let n = names.len().min(counts.len());
    out.push('{');
    for i in 0..n {
        if i > 0 {
            out.push(',');
        }
        out.push('"');
        out.push_str(names[i]);
        out.push_str("\":");
        push_u64_dec(out, counts[i]);
    }
    out.push('}');
}

/// Formats `svm_smp::direct_vfs::counts_json` into a single pre-sized `String`.
pub fn format_direct_vfs_counts_json(names: &[&str], counts: &[u64]) -> String {
    let n = names.len().min(counts.len());
    let mut cap = 2usize;
    for name in &names[..n] {
        cap = cap.saturating_add(name.len() + 24);
    }
    let mut out = String::with_capacity(cap);
    write_direct_vfs_counts_json_into(&mut out, names, counts);
    out
}

/// Stack-backed deduplicating PCI `(bus, dev, func)` set that avoids heap allocations
/// whenever the distinct BDF count fits within `N`.
pub struct InlineBdfSet<const N: usize> {
    inline: [(u8, u8, u8); N],
    len: usize,
    spilled: Option<Vec<(u8, u8, u8)>>,
}

impl<const N: usize> Default for InlineBdfSet<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> InlineBdfSet<N> {
    /// Creates an empty stack-backed PCI BDF set.
    #[inline]
    pub const fn new() -> Self {
        Self {
            inline: [(0, 0, 0); N],
            len: 0,
            spilled: None,
        }
    }

    /// Clears all entries while retaining any spilled heap capacity.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
        if let Some(vec) = self.spilled.as_mut() {
            vec.clear();
        }
    }

    /// Returns the number of distinct BDF entries stored.
    #[inline]
    pub fn len(&self) -> usize {
        match self.spilled.as_ref() {
            Some(vec) => vec.len(),
            None => self.len,
        }
    }

    /// Returns `true` when no BDF entries are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Returns a contiguous slice of all distinct BDFs in insertion order.
    #[inline]
    pub fn as_slice(&self) -> &[(u8, u8, u8)] {
        match self.spilled.as_ref() {
            Some(vec) => vec.as_slice(),
            None => &self.inline[..self.len],
        }
    }

    /// Returns `true` if `bdf` is already present.
    #[inline]
    pub fn contains(&self, bdf: (u8, u8, u8)) -> bool {
        self.as_slice().contains(&bdf)
    }

    /// Inserts `bdf` if absent, preserving insertion order. Returns `true` if inserted.
    #[inline]
    pub fn insert_unique(&mut self, bdf: (u8, u8, u8)) -> bool {
        if let Some(vec) = self.spilled.as_mut() {
            if vec.contains(&bdf) {
                return false;
            }
            vec.push(bdf);
            return true;
        }
        if self.inline[..self.len].contains(&bdf) {
            return false;
        }
        if self.len < N {
            self.inline[self.len] = bdf;
            self.len += 1;
            return true;
        }
        let mut vec = Vec::with_capacity(N.saturating_mul(2).max(8));
        vec.extend_from_slice(&self.inline[..self.len]);
        vec.push(bdf);
        self.spilled = Some(vec);
        true
    }

    /// Inserts every unique BDF from `iter` in order.
    #[inline]
    pub fn extend_unique(&mut self, iter: impl IntoIterator<Item = (u8, u8, u8)>) {
        for bdf in iter {
            let _ = self.insert_unique(bdf);
        }
    }
}

/// Converts an owned `Vec<u8>` into a `String` without copying or reallocating when `bytes`
/// is already valid UTF-8, falling back to lossy UTF-8 replacement only on invalid sequences.
#[inline]
pub fn vec_into_utf8_lossy(bytes: Vec<u8>) -> String {
    match String::from_utf8(bytes) {
        Ok(valid) => valid,
        Err(err) => String::from_utf8_lossy(err.as_bytes()).into_owned(),
    }
}

/// Replaces the contents of `dst` with `src` in place, reusing `dst`'s existing allocation.
#[inline]
pub fn assign_str(dst: &mut String, src: &str) {
    dst.clear();
    dst.push_str(src);
}

/// Replaces `dst` with `Some(src)`, reusing an existing `String` buffer when `dst` is `Some`.
#[inline]
pub fn assign_option_str(dst: &mut Option<String>, src: &str) {
    if let Some(existing) = dst.as_mut() {
        existing.clear();
        existing.push_str(src);
    } else {
        *dst = Some(String::from(src));
    }
}

/// Collects `u32` identifiers into `out` sorted in descending order, using an insertion-sort
/// fast path for small counts and reusing `out`'s existing capacity.
pub fn collect_descending_u32_into(iter: impl IntoIterator<Item = u32>, out: &mut Vec<u32>) {
    out.clear();
    out.extend(iter);
    if out.len() <= 16 {
        for i in 1..out.len() {
            let key = out[i];
            let mut j = i;
            while j > 0 && out[j - 1] < key {
                out[j] = out[j - 1];
                j -= 1;
            }
            out[j] = key;
        }
    } else {
        out.sort_unstable_by(|a, b| b.cmp(a));
    }
}

/// Collects `u32` identifiers in descending order with a stack fast path for `<= 16` items
/// so typical callers perform at most one exact-sized allocation (zero when empty).
pub fn collect_descending_u32(iter: impl IntoIterator<Item = u32>) -> Vec<u32> {
    let mut stack = [0u32; 16];
    let mut len = 0usize;
    let mut overflow: Option<Vec<u32>> = None;
    for id in iter {
        if let Some(vec) = overflow.as_mut() {
            vec.push(id);
        } else if len < stack.len() {
            let mut j = len;
            while j > 0 && stack[j - 1] < id {
                stack[j] = stack[j - 1];
                j -= 1;
            }
            stack[j] = id;
            len += 1;
        } else {
            let mut vec = Vec::with_capacity(32);
            vec.extend_from_slice(&stack);
            vec.push(id);
            overflow = Some(vec);
        }
    }
    if let Some(mut vec) = overflow {
        vec.sort_unstable_by(|a, b| b.cmp(a));
        vec
    } else if len == 0 {
        Vec::new()
    } else {
        let mut out = Vec::with_capacity(len);
        out.extend_from_slice(&stack[..len]);
        out
    }
}

/// Returns `true` iff `s` is the exact canonical base-10 formatting of `value`
/// (ASCII digits only, no leading `+`, and no leading zeros unless `value == 0`).
#[inline]
pub fn matches_u64_dec(s: &str, value: u64) -> bool {
    let bytes = s.as_bytes();
    if bytes.is_empty() || bytes.len() > 20 {
        return false;
    }
    if bytes.len() > 1 && bytes[0] == b'0' {
        return false;
    }
    let mut acc = 0u64;
    for &b in bytes {
        let d = b.wrapping_sub(b'0');
        if d > 9 {
            return false;
        }
        let Some(mul) = acc.checked_mul(10) else {
            return false;
        };
        let Some(next) = mul.checked_add(u64::from(d)) else {
            return false;
        };
        acc = next;
    }
    acc == value
}

/// Returns `true` iff `name` matches `"guest:<surface>"` (when `launch` is `None`) or
/// `"guest:<surface>:<launch>"` (when `launch` is `Some`), without allocating.
#[inline]
pub fn matches_guest_tag(name: &str, surface: u64, launch: Option<u32>) -> bool {
    let Some(rest) = name.strip_prefix("guest:") else {
        return false;
    };
    match launch {
        Some(launch_id) => rest.split_once(':').is_some_and(|(s, l)| {
            matches_u64_dec(s, surface) && matches_u64_dec(l, u64::from(launch_id))
        }),
        None => matches_u64_dec(rest, surface),
    }
}

/// Writes `"<label> (minimized)"` into `out` after clearing it, reusing capacity.
#[inline]
pub fn write_minimized_name_into(out: &mut String, label: &str) {
    out.clear();
    out.reserve(label.len().saturating_add(12));
    out.push_str(label);
    out.push_str(" (minimized)");
}

/// Formats `"<label> (minimized)"` in a single exact-sized allocation.
#[inline]
pub fn format_minimized_name(label: &str) -> String {
    let mut out = String::with_capacity(label.len().saturating_add(12));
    out.push_str(label);
    out.push_str(" (minimized)");
    out
}

/// Collects indices of items in `items` for which `is_pinned(item)` returns `false`,
/// reusing `out`'s existing buffer so callers avoid cloning full task descriptors.
pub fn collect_unpinned_indices_into<T>(
    items: &[T],
    mut is_pinned: impl FnMut(&T) -> bool,
    out: &mut Vec<usize>,
) {
    out.clear();
    for (idx, item) in items.iter().enumerate() {
        if !is_pinned(item) {
            out.push(idx);
        }
    }
}

/// Updates a cached `(key, payload)` slot only when `key` or `payload` differs from the
/// cached contents, reusing the cached `Vec<u8>` buffer in place when updating.
/// Returns `true` iff the payload changed.
pub fn update_cached_payload_if_changed<K: Copy + PartialEq>(
    cached: &mut Option<(K, Vec<u8>)>,
    key: K,
    payload: &[u8],
) -> bool {
    if let Some((prev_key, prev_buf)) = cached.as_mut() {
        if *prev_key == key && prev_buf.as_slice() == payload {
            return false;
        }
        *prev_key = key;
        prev_buf.clear();
        prev_buf.extend_from_slice(payload);
        true
    } else {
        *cached = Some((key, payload.to_vec()));
        true
    }
}

/// Rounds floating-point refresh rates `(r + 0.5) as u32` into `out`, reusing its allocation.
pub fn round_refresh_rates_into(rates: &[f32], out: &mut Vec<u32>) {
    out.clear();
    out.reserve(rates.len());
    for &r in rates {
        out.push((r + 0.5) as u32);
    }
}

/// Estimates byte capacity for CSV-joining `mounts` or space-joining `args` with 1-byte delimiters.
#[inline]
pub fn joined_str_capacity<S: AsRef<str>>(items: &[S]) -> usize {
    if items.is_empty() {
        return 0;
    }
    let mut total = items.len().saturating_sub(1);
    for item in items {
        total = total.saturating_add(item.as_ref().len());
    }
    total
}
