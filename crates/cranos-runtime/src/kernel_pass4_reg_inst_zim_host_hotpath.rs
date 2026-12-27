#![forbid(unsafe_code)]

//! Pure-safe, zero-allocation hot-path helpers for bare-metal kernel Pass-4 modules
//! (`app_registry`, `app_installer`, `zim`, `interactive`, `cranpose_host`,
//! `vm_snapshot_store/save`).

use alloc::string::String;
use alloc::vec::Vec;
use core::fmt;
use core::ops::{Deref, DerefMut};

use crate::desktop_host_openai_hotpath::ControlOwnerKind;
use crate::sealed;
use crate::vm_snapshot::{
    DISK_SNAPSHOT_ALIGN, MAX_SNAPSHOT_CHUNKS, MAX_SNAPSHOT_VCPUS, MAX_SNAPSHOT_VIRTIO_DEVS,
    MAX_XSAVE_BYTES, SNAPSHOT_VERSION, SNAPSHOT_VERSION_V2, SNAPSHOT_VERSION_V3,
    SNAPSHOT_VERSION_V4, SNAPSHOT_VERSION_V5, SnapshotManifest,
};
use crate::zim_core;
use crate::zygote::MAX_ZYGOTE_APPS_PER_GROUP;

const VCPU_FIXED_BYTES: usize = 1 + 32 * 8 + 10 * 16 + 2;
const CHUNK_WIRE_BYTES: usize = 4 + 8 + 4 + 32;
const VIRTIO_DEV_WIRE_BYTES: usize = 45 + 3 * 31;
const SMP_VCPU_WIRE_BYTES: usize = 8 + 1 + 14 * 4 + 2 * 8 + 8 * 8;
const PLATFORM_V2_FIXED_BYTES: usize = 104;

/// Fixed-capacity UTF-8 stack buffer implementing [`core::fmt::Write`] with zero heap allocation.
/// Writes that exceed `N` bytes truncate cleanly on UTF-8 character boundaries.
#[derive(Clone, Copy, Debug)]
pub struct StackFmtBuf<const N: usize> {
    buf: [u8; N],
    len: usize,
}

impl<const N: usize> Default for StackFmtBuf<N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const N: usize> StackFmtBuf<N> {
    /// Creates an empty stack-allocated UTF-8 formatting buffer.
    #[inline]
    pub const fn new() -> Self {
        Self {
            buf: [0u8; N],
            len: 0,
        }
    }

    /// Resets the buffer length to zero without zeroing unused backing bytes.
    #[inline]
    pub fn clear(&mut self) {
        self.len = 0;
    }

    /// Returns the currently formatted UTF-8 string slice.
    #[inline]
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.buf[..self.len]).unwrap_or("")
    }

    /// Returns the number of bytes currently written.
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero bytes have been written.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Appends `s`, truncating cleanly at the last full UTF-8 char boundary if `N` is exceeded.
    #[inline]
    pub fn push_str_trunc(&mut self, s: &str) {
        let avail = N.saturating_sub(self.len);
        if avail == 0 {
            return;
        }
        let bytes = s.as_bytes();
        let copy_len = if bytes.len() <= avail {
            bytes.len()
        } else {
            let mut end = avail;
            while end > 0 && !s.is_char_boundary(end) {
                end -= 1;
            }
            end
        };
        self.buf[self.len..self.len + copy_len].copy_from_slice(&bytes[..copy_len]);
        self.len += copy_len;
    }

    /// Appends an unsigned 64-bit decimal integer without going through `core::fmt`.
    #[inline]
    pub fn push_u64_dec(&mut self, mut n: u64) {
        let mut digits = [0u8; 20];
        let mut idx = digits.len();
        loop {
            idx -= 1;
            digits[idx] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        let slice = &digits[idx..];
        let avail = N.saturating_sub(self.len);
        let copy_len = slice.len().min(avail);
        self.buf[self.len..self.len + copy_len].copy_from_slice(&slice[..copy_len]);
        self.len += copy_len;
    }
}

impl<const N: usize> fmt::Write for StackFmtBuf<N> {
    #[inline]
    fn write_str(&mut self, s: &str) -> fmt::Result {
        self.push_str_trunc(s);
        Ok(())
    }
}

/// Formats a [`ControlOwnerKind`] directly into a 48-byte stack UTF-8 buffer with zero heap
/// allocations (`"guest:<id>"`, `"app:<surface>"`, `"desktop:<label>"`, or `"shell"`).
#[inline]
pub fn format_control_owner_stack(owner: ControlOwnerKind<'_>) -> StackFmtBuf<48> {
    let mut out = StackFmtBuf::new();
    match owner {
        ControlOwnerKind::Guest(id) => {
            out.push_str_trunc("guest:");
            out.push_u64_dec(id);
        }
        ControlOwnerKind::App(surface) => {
            out.push_str_trunc("app:");
            out.push_u64_dec(surface);
        }
        ControlOwnerKind::Desktop(app_lower) => {
            out.push_str_trunc("desktop:");
            out.push_str_trunc(app_lower);
        }
        ControlOwnerKind::Shell => out.push_str_trunc("shell"),
    }
    out
}

/// Safe, `Copy`-backed inline list storing up to `N` elements on the stack before spilling to a
/// heap [`Vec`], dereferencing directly to `&[T]` and `&mut [T]` with zero `unsafe`.
#[derive(Clone, Debug)]
pub enum CopyInlineList<T: Copy, const N: usize> {
    /// Stack-resident storage used whenever `len <= N`.
    Inline {
        /// Backing inline array (`buf[..len]` holds active items).
        buf: [T; N],
        /// Number of active elements in `buf`.
        len: usize,
    },
    /// Heap fallback used only when more than `N` items are pushed.
    Spill(Vec<T>),
}

impl<T: Copy, const N: usize> CopyInlineList<T, N> {
    /// Creates an empty inline list using `zero` to initialize unused stack slots.
    #[inline]
    pub const fn new(zero: T) -> Self {
        Self::Inline {
            buf: [zero; N],
            len: 0,
        }
    }

    /// Returns the active elements as a contiguous slice.
    #[inline]
    pub fn as_slice(&self) -> &[T] {
        match self {
            Self::Inline { buf, len } => &buf[..*len],
            Self::Spill(v) => v.as_slice(),
        }
    }

    /// Returns the active elements as a contiguous mutable slice.
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        match self {
            Self::Inline { buf, len } => &mut buf[..*len],
            Self::Spill(v) => v.as_mut_slice(),
        }
    }

    /// Returns the number of active elements.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Spill(v) => v.len(),
        }
    }

    /// Returns `true` when zero elements are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends `value`, spilling to a heap [`Vec`] only when capacity `N` is exceeded.
    #[inline]
    pub fn push(&mut self, value: T) {
        match self {
            Self::Inline { buf, len } if *len < N => {
                buf[*len] = value;
                *len += 1;
            }
            Self::Inline { buf, len } => {
                let mut v = Vec::with_capacity((*len).saturating_add(8));
                v.extend_from_slice(&buf[..*len]);
                v.push(value);
                *self = Self::Spill(v);
            }
            Self::Spill(v) => v.push(value),
        }
    }

    /// Clears all active elements while keeping stack mode or existing heap capacity.
    #[inline]
    pub fn clear(&mut self) {
        match self {
            Self::Inline { len, .. } => *len = 0,
            Self::Spill(v) => v.clear(),
        }
    }
}

impl<T: Copy, const N: usize> Deref for CopyInlineList<T, N> {
    type Target = [T];

    #[inline]
    fn deref(&self) -> &[T] {
        self.as_slice()
    }
}

impl<T: Copy, const N: usize> DerefMut for CopyInlineList<T, N> {
    #[inline]
    fn deref_mut(&mut self) -> &mut [T] {
        self.as_mut_slice()
    }
}

/// Owned by-value iterator over [`CopyInlineList`].
pub enum CopyInlineIntoIter<T: Copy, const N: usize> {
    /// Iterating over stack-resident elements.
    Inline {
        /// Owned inline array.
        buf: [T; N],
        /// Next unread index.
        pos: usize,
        /// Total valid elements.
        len: usize,
    },
    /// Iterating over spilled heap elements.
    Spill(alloc::vec::IntoIter<T>),
}

impl<T: Copy, const N: usize> Iterator for CopyInlineIntoIter<T, N> {
    type Item = T;

    #[inline]
    fn next(&mut self) -> Option<T> {
        match self {
            Self::Inline { buf, pos, len } => {
                if *pos < *len {
                    let item = buf[*pos];
                    *pos += 1;
                    Some(item)
                } else {
                    None
                }
            }
            Self::Spill(iter) => iter.next(),
        }
    }

    #[inline]
    fn size_hint(&self) -> (usize, Option<usize>) {
        match self {
            Self::Inline { pos, len, .. } => {
                let rem = len.saturating_sub(*pos);
                (rem, Some(rem))
            }
            Self::Spill(iter) => iter.size_hint(),
        }
    }
}

impl<T: Copy, const N: usize> ExactSizeIterator for CopyInlineIntoIter<T, N> {}

impl<T: Copy, const N: usize> IntoIterator for CopyInlineList<T, N> {
    type Item = T;
    type IntoIter = CopyInlineIntoIter<T, N>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        match self {
            Self::Inline { buf, len } => CopyInlineIntoIter::Inline { buf, pos: 0, len },
            Self::Spill(v) => CopyInlineIntoIter::Spill(v.into_iter()),
        }
    }
}

impl<'a, T: Copy, const N: usize> IntoIterator for &'a CopyInlineList<T, N> {
    type Item = &'a T;
    type IntoIter = core::slice::Iter<'a, T>;

    #[inline]
    fn into_iter(self) -> Self::IntoIter {
        self.as_slice().iter()
    }
}

/// Safe inline list for non-`Copy` items storing up to `N` values on the stack before spilling to
/// a heap [`Vec`].
#[derive(Debug)]
pub enum InlineList<T, const N: usize> {
    /// Stack-resident array (`buf[..len]` are `Some`).
    Inline {
        /// Inline option slots.
        buf: [Option<T>; N],
        /// Number of populated slots.
        len: usize,
    },
    /// Heap fallback when more than `N` items are inserted.
    Spill(Vec<T>),
}

impl<T, const N: usize> Default for InlineList<T, N> {
    fn default() -> Self {
        Self::new()
    }
}

impl<T, const N: usize> InlineList<T, N> {
    /// Creates an empty stack-resident list.
    #[inline]
    pub const fn new() -> Self {
        Self::Inline {
            buf: [const { None }; N],
            len: 0,
        }
    }

    /// Returns the number of elements stored.
    #[inline]
    pub fn len(&self) -> usize {
        match self {
            Self::Inline { len, .. } => *len,
            Self::Spill(v) => v.len(),
        }
    }

    /// Returns `true` when zero elements are stored.
    #[inline]
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    /// Appends `value`, spilling to a heap [`Vec`] only when capacity `N` is exceeded.
    #[inline]
    pub fn push(&mut self, value: T) {
        match self {
            Self::Inline { buf, len } if *len < N => {
                buf[*len] = Some(value);
                *len += 1;
            }
            Self::Inline { buf, len } => {
                let mut v = Vec::with_capacity((*len).saturating_add(8));
                for slot in buf.iter_mut().take(*len) {
                    if let Some(item) = slot.take() {
                        v.push(item);
                    }
                }
                v.push(value);
                *self = Self::Spill(v);
            }
            Self::Spill(v) => v.push(value),
        }
    }

    /// Returns `true` when any stored element satisfies `pred`.
    #[inline]
    pub fn any(&self, mut pred: impl FnMut(&T) -> bool) -> bool {
        match self {
            Self::Inline { buf, len } => buf
                .iter()
                .take(*len)
                .any(|slot| slot.as_ref().is_some_and(&mut pred)),
            Self::Spill(v) => v.iter().any(pred),
        }
    }

    /// Consumes all stored elements in insertion order, invoking `f` on each.
    #[inline]
    pub fn drain_each(&mut self, mut f: impl FnMut(T)) {
        match self {
            Self::Inline { buf, len } => {
                let n = core::mem::replace(len, 0);
                for slot in buf.iter_mut().take(n) {
                    if let Some(item) = slot.take() {
                        f(item);
                    }
                }
            }
            Self::Spill(v) => {
                for item in v.drain(..) {
                    f(item);
                }
            }
        }
    }
}

fn manifest_body_len_noalloc(m: &SnapshotManifest) -> Result<usize, &'static str> {
    if m.name.is_empty() || m.name.len() > 64 {
        return Err("invalid snapshot name length");
    }
    if m.vcpus.is_empty() || m.vcpus.len() > MAX_SNAPSHOT_VCPUS {
        return Err("invalid snapshot vcpu count");
    }
    if m.chunks.len() > MAX_SNAPSHOT_CHUNKS {
        return Err("too many snapshot chunks");
    }
    if let Some(ref p) = m.platform
        && p.virtio_devs.len() > MAX_SNAPSHOT_VIRTIO_DEVS
    {
        return Err("too many snapshot virtio devices");
    }
    let has_image_id = m.platform.as_ref().is_some_and(|p| p.image.has_identity());
    let has_smp_state = m.platform.as_ref().is_some_and(|p| {
        !p.smp_vcpus.is_empty()
            || !p.app_key.is_empty()
            || p.image.size != 0
            || p.home_write_seq != 0
    });
    let group = m.platform.as_ref().and_then(|p| p.group.as_ref());
    if group.is_some() && !has_image_id {
        return Err("the copy of a shared guest needs its image");
    }
    let version = if group.is_some() {
        SNAPSHOT_VERSION_V5
    } else if has_image_id {
        SNAPSHOT_VERSION_V4
    } else if has_smp_state {
        SNAPSHOT_VERSION_V3
    } else if m.platform.is_some() {
        SNAPSHOT_VERSION_V2
    } else {
        SNAPSHOT_VERSION
    };

    let mut body_len = 8 + 4 + 4 + 8 + 2 + m.name.len() + 6 + 2;
    for vc in &m.vcpus {
        if vc.xsave.len() > MAX_XSAVE_BYTES {
            return Err("snapshot xsave payload too large");
        }
        body_len += VCPU_FIXED_BYTES + vc.xsave.len();
    }
    body_len += 4 + m.chunks.len() * CHUNK_WIRE_BYTES;
    if let Some(ref p) = m.platform {
        body_len += PLATFORM_V2_FIXED_BYTES + p.virtio_devs.len() * VIRTIO_DEV_WIRE_BYTES;
        if version >= SNAPSHOT_VERSION_V3 {
            if p.smp_vcpus.len() > MAX_SNAPSHOT_VCPUS {
                return Err("too many smp vcpu snapshots");
            }
            if p.app_key.len() > 128 {
                return Err("snapshot app_key too long");
            }
            body_len += 2
                + p.app_key.len()
                + 8
                + if has_image_id { 32 } else { 0 }
                + 8
                + 2
                + p.smp_vcpus.len() * SMP_VCPU_WIRE_BYTES;
        }
    }
    if let Some(group) = group {
        if group.apps.len() > MAX_ZYGOTE_APPS_PER_GROUP {
            return Err("too many programs in the copy of a shared guest");
        }
        body_len += 4 + 4 + 1;
        for app in &group.apps {
            let plen =
                u8::try_from(app.program.len()).map_err(|_| "the name of a program is too long")?;
            let llen =
                u8::try_from(app.label.len()).map_err(|_| "the name of a program is too long")?;
            body_len += 4 + 4 + 1 + usize::from(plen) + 1 + usize::from(llen);
        }
    }
    Ok(body_len)
}

fn open_packed_aligned_header_len(
    manifest: &SnapshotManifest,
    stored_len: usize,
) -> Result<u64, &'static str> {
    if stored_len != manifest.chunks.len() {
        return Err("disk snapshot payload count mismatch");
    }
    let body_len = manifest_body_len_noalloc(manifest)?;
    let manifest_len = body_len
        .checked_add(32)
        .ok_or("disk snapshot header overflow")?;
    let chunk_count = manifest.chunks.len();
    let raw_len = 24usize
        .checked_add(manifest_len)
        .and_then(|v| v.checked_add(chunk_count.checked_mul(8)?))
        .and_then(|v| v.checked_add(stored_len.checked_mul(4)?))
        .and_then(|v| v.checked_add(32))
        .ok_or("disk snapshot header overflow")?;
    let aligned = raw_len
        .checked_next_multiple_of(DISK_SNAPSHOT_ALIGN)
        .ok_or("disk snapshot header overflow")?;
    Ok(aligned as u64)
}

/// Computes `(first_chunk_offset, total_copy_bytes)` for an unencrypted `CRANDSK3` snapshot with
/// `chunk_count` uniformly sized chunks (`uniform_len`) in `O(1)` with zero heap allocations and
/// zero SHA-256 serialization. Exact parity with `encode_packed_header` + `Head::Open::places`.
pub fn open_packed_snapshot_span_uniform(
    manifest: &SnapshotManifest,
    chunk_count: usize,
    uniform_len: u32,
) -> Result<(u64, u64), &'static str> {
    let head = open_packed_aligned_header_len(manifest, chunk_count)?;
    if chunk_count == 0 {
        return Ok((head, head));
    }
    let align = DISK_SNAPSHOT_ALIGN as u64;
    let padded = u64::from(uniform_len)
        .div_ceil(align)
        .checked_mul(align)
        .ok_or("disk snapshot chunk offset overflow")?;
    let last_offset = (chunk_count as u64 - 1)
        .checked_mul(padded)
        .and_then(|span| head.checked_add(span))
        .ok_or("disk snapshot total size overflow")?;
    let _total_after_last_padded = last_offset
        .checked_add(padded)
        .ok_or("disk snapshot total size overflow")?;
    let end = last_offset
        .checked_add(u64::from(uniform_len))
        .ok_or("disk snapshot total size overflow")?;
    Ok((head, end))
}

/// Computes `(first_chunk_offset, total_copy_bytes)` for an unencrypted `CRANDSK3` snapshot from
/// arbitrary packed chunk lengths with zero heap allocations and zero SHA-256 serialization.
pub fn open_packed_snapshot_span(
    manifest: &SnapshotManifest,
    stored: &[u32],
) -> Result<(u64, u64), &'static str> {
    let head = open_packed_aligned_header_len(manifest, stored.len())?;
    let Some((&last_len, prefix)) = stored.split_last() else {
        return Ok((head, head));
    };
    let align = DISK_SNAPSHOT_ALIGN as u64;
    let mut cur = head;
    for &len in prefix {
        let padded = u64::from(len)
            .div_ceil(align)
            .checked_mul(align)
            .ok_or("disk snapshot chunk offset overflow")?;
        cur = cur
            .checked_add(padded)
            .ok_or("disk snapshot total size overflow")?;
    }
    let last_padded = u64::from(last_len)
        .div_ceil(align)
        .checked_mul(align)
        .ok_or("disk snapshot chunk offset overflow")?;
    let _check_total = cur
        .checked_add(last_padded)
        .ok_or("disk snapshot total size overflow")?;
    let end = cur
        .checked_add(u64::from(last_len))
        .ok_or("disk snapshot total size overflow")?;
    Ok((head, end))
}

/// Computes `(first_chunk_offset, total_copy_bytes)` for an unencrypted `CRANDSK3` snapshot
/// directly from [`sealed::Block`] metadata without collecting a temporary `Vec<u32>`.
pub fn open_packed_snapshot_span_blocks(
    manifest: &SnapshotManifest,
    blocks: &[sealed::Block],
) -> Result<(u64, u64), &'static str> {
    let head = open_packed_aligned_header_len(manifest, blocks.len())?;
    let Some((last, prefix)) = blocks.split_last() else {
        return Ok((head, head));
    };
    let align = DISK_SNAPSHOT_ALIGN as u64;
    let mut cur = head;
    for block in prefix {
        let padded = u64::from(block.len)
            .div_ceil(align)
            .checked_mul(align)
            .ok_or("disk snapshot chunk offset overflow")?;
        cur = cur
            .checked_add(padded)
            .ok_or("disk snapshot total size overflow")?;
    }
    let last_padded = u64::from(last.len)
        .div_ceil(align)
        .checked_mul(align)
        .ok_or("disk snapshot chunk offset overflow")?;
    let _check_total = cur
        .checked_add(last_padded)
        .ok_or("disk snapshot total size overflow")?;
    let end = cur
        .checked_add(u64::from(last.len))
        .ok_or("disk snapshot total size overflow")?;
    Ok((head, end))
}

/// Computes `(first_chunk_offset, total_copy_bytes)` for an encrypted `CRANSEAL` snapshot with
/// `chunk_count` uniformly sized chunks (`uniform_len`) in `O(1)` with zero heap allocations.
/// Exact parity with [`sealed::places`].
pub fn sealed_snapshot_span_uniform(
    about_len: usize,
    chunk_count: usize,
    uniform_len: u32,
) -> Result<(u64, u64), &'static str> {
    let head = sealed::head_bytes(about_len, chunk_count).ok_or("sealed snapshot head overflow")?;
    let head_u64 = head as u64;
    if chunk_count == 0 {
        return Ok((head_u64, head_u64));
    }
    let align = DISK_SNAPSHOT_ALIGN as u64;
    let padded = u64::from(uniform_len)
        .checked_next_multiple_of(align)
        .ok_or("sealed snapshot chunk align overflow")?;
    let end = (chunk_count as u64)
        .checked_mul(padded)
        .and_then(|span| head_u64.checked_add(span))
        .ok_or("sealed snapshot total size overflow")?;
    Ok((head_u64, end))
}

/// Computes `(first_chunk_offset, total_copy_bytes)` for an encrypted `CRANSEAL` snapshot from
/// arbitrary packed chunk lengths with zero heap allocations. Exact parity with [`sealed::places`].
pub fn sealed_snapshot_span_lens(
    about_len: usize,
    stored: &[u32],
) -> Result<(u64, u64), &'static str> {
    let head =
        sealed::head_bytes(about_len, stored.len()).ok_or("sealed snapshot head overflow")?;
    let head_u64 = head as u64;
    let align = DISK_SNAPSHOT_ALIGN as u64;
    let mut at = head_u64;
    for &len in stored {
        let padded = u64::from(len)
            .checked_next_multiple_of(align)
            .ok_or("sealed snapshot chunk align overflow")?;
        at = at
            .checked_add(padded)
            .ok_or("sealed snapshot total size overflow")?;
    }
    Ok((head_u64, at))
}

/// Computes `(first_chunk_offset, total_copy_bytes)` for an encrypted `CRANSEAL` snapshot directly
/// from [`sealed::Block`] slices with zero heap allocations.
pub fn sealed_snapshot_span_blocks(
    about_len: usize,
    blocks: &[sealed::Block],
) -> Result<(u64, u64), &'static str> {
    let head =
        sealed::head_bytes(about_len, blocks.len()).ok_or("sealed snapshot head overflow")?;
    let head_u64 = head as u64;
    let align = DISK_SNAPSHOT_ALIGN as u64;
    let mut at = head_u64;
    for block in blocks {
        let padded = u64::from(block.len)
            .checked_next_multiple_of(align)
            .ok_or("sealed snapshot chunk align overflow")?;
        at = at
            .checked_add(padded)
            .ok_or("sealed snapshot total size overflow")?;
    }
    Ok((head_u64, at))
}

/// Inspects a raw OpenZIM directory entry header without scanning URL/title NUL terminators:
/// returns `Ok(Some(target_idx))` for redirect entries (`mime == 0xFFFF`), `Ok(None)` for valid
/// content headers (`len >= 16`), or the exact [`zim_core::parse_dir_entry`] truncation error.
#[inline]
pub fn zim_dir_entry_redirect_target(raw: &[u8]) -> Result<Option<u32>, &'static str> {
    if raw.len() < 12 {
        return Err("directory entry past EOF");
    }
    if zim_core::le16(raw, 0) == 0xFFFF {
        Ok(Some(zim_core::le32(raw, 8)))
    } else if raw.len() < 16 {
        Err("short content directory entry")
    } else {
        Ok(None)
    }
}

/// Owned AUR RPC v5 search hit retained inside [`TopAurSlots`].
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct TopAurEntry {
    /// Package name.
    pub name: String,
    /// Package version string.
    pub version: String,
    /// Package description string.
    pub description: String,
    /// AUR vote count used for descending ranking.
    pub votes: u32,
}

/// Fixed-capacity stack selector retaining the top `K` AUR hits by descending votes (breaking ties
/// stably by insertion order). Once full, lower-or-equal vote hits are rejected in `O(1)` with
/// zero allocations, and higher-voted hits recycle the evicted entry's `String` heap capacities in
/// place.
#[derive(Clone, Debug)]
pub struct TopAurSlots<const K: usize> {
    items: [Option<TopAurEntry>; K],
    len: usize,
}

impl<const K: usize> Default for TopAurSlots<K> {
    fn default() -> Self {
        Self::new()
    }
}

impl<const K: usize> TopAurSlots<K> {
    /// Creates an empty top-`K` AUR hit selector.
    #[inline]
    pub const fn new() -> Self {
        Self {
            items: [const { None }; K],
            len: 0,
        }
    }

    /// Resets active count to zero while keeping allocated `String` buffers in slots for reuse
    /// across repeated searches with zero steady-state allocations.
    #[inline]
    pub fn clear_keep_capacity(&mut self) {
        self.len = 0;
    }

    /// Returns the number of currently retained top hits (`<= K`).
    #[inline]
    pub const fn len(&self) -> usize {
        self.len
    }

    /// Returns `true` when zero hits have been retained.
    #[inline]
    pub const fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Considers `(name, version, description, votes)` from a short-lived parser callback,
    /// rejecting out-of-top-`K` items with zero allocations and recycling evicted `String`
    /// capacities in place when promoting a higher-voted package.
    #[inline]
    pub fn push(&mut self, name: &str, version: &str, description: &str, votes: u32) {
        if K == 0 {
            return;
        }
        if self.len == K
            && self.items[K - 1]
                .as_ref()
                .is_some_and(|last| votes <= last.votes)
        {
            return;
        }
        let target_slot = if self.len == K { K - 1 } else { self.len };
        let entry = match self.items[target_slot].take() {
            Some(mut recycled) => {
                recycled.name.clear();
                recycled.name.push_str(name);
                recycled.version.clear();
                recycled.version.push_str(version);
                recycled.description.clear();
                recycled.description.push_str(description);
                recycled.votes = votes;
                recycled
            }
            None => TopAurEntry {
                name: String::from(name),
                version: String::from(version),
                description: String::from(description),
                votes,
            },
        };
        let mut pos = target_slot;
        while pos > 0 {
            if self.items[pos - 1]
                .as_ref()
                .is_some_and(|prev| prev.votes < votes)
            {
                self.items[pos] = self.items[pos - 1].take();
                pos -= 1;
            } else {
                break;
            }
        }
        self.items[pos] = Some(entry);
        if self.len < K {
            self.len += 1;
        }
    }

    /// Borrows retained top hits in exact descending `votes` (stable insertion) order.
    #[inline]
    pub fn iter(&self) -> impl Iterator<Item = &TopAurEntry> + '_ {
        self.items.iter().take(self.len).filter_map(Option::as_ref)
    }

    /// Moves all retained top hits out in exact descending `votes` order with zero clones.
    #[inline]
    pub fn drain_each(&mut self, mut f: impl FnMut(TopAurEntry)) {
        let n = core::mem::replace(&mut self.len, 0);
        for slot in self.items.iter_mut().take(n) {
            if let Some(entry) = slot.take() {
                f(entry);
            }
        }
    }
}

/// Streams the installer "Installing ..." status message directly into `out`, avoiding any
/// temporary `place: String` allocation when targeting an existing container image.
pub fn write_installing_status_for_target_into(
    out: &mut String,
    package: &str,
    source_label: &str,
    target_image_and_label: Option<(&str, &str)>,
    again_suffix: &str,
) {
    out.clear();
    out.push_str("Installing '");
    out.push_str(package);
    out.push_str("' (");
    out.push_str(source_label);
    out.push_str(") into ");
    match target_image_and_label {
        Some((image, label)) => {
            out.push_str(image);
            out.push_str(".img of '");
            out.push_str(label);
            out.push('\'');
        }
        None => out.push_str("new isolated container"),
    }
    out.push_str("...");
    out.push_str(again_suffix);
}

/// Returns `true` when `haystack` equals the concatenation `a + sep + b` with zero heap
/// allocations.
#[inline]
pub fn str_equals_joined2(haystack: &str, a: &str, sep: &str, b: &str) -> bool {
    if haystack.len() != a.len().saturating_add(sep.len()).saturating_add(b.len()) {
        return false;
    }
    let hb = haystack.as_bytes();
    let ab = a.as_bytes();
    let sb = sep.as_bytes();
    let bb = b.as_bytes();
    &hb[..ab.len()] == ab
        && &hb[ab.len()..ab.len() + sb.len()] == sb
        && &hb[ab.len() + sb.len()..] == bb
}
