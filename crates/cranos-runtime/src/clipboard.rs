#![forbid(unsafe_code)]
//! Multi-MIME CranOS Clipboard Manager & Container Transfer Policy.
//!
//! Security & UX invariants:
//! - **Container -> CranOS**: immediate (any copy inside a Wayland/X11 container lands in the
//!   CranOS clipboard manager right away with all offered Linux MIME types preserved).
//! - **CranOS -> Container**: gated per container by [`ClipboardPolicy`]:
//!   - [`ClipboardPolicy::Manual`] (default): a container cannot read the host clipboard until
//!     the user clicks **Paste Clip** (or **Send to Container**) to explicitly approve the current
//!     clipboard generation for that container.
//!   - [`ClipboardPolicy::Auto`] (`+clip=auto` or live toggle): host clipboard updates become
//!     visible to the container automatically (never echoing back an entry that came from the same
//!     container).
//! - **All Linux MIME types**: arbitrary MIME strings (1..=128 ASCII bytes) and binary payloads
//!   (`text/plain;charset=utf-8`, `text/html`, `image/png`, `text/uri-list`, custom binary types)
//!   round-trip losslessly over the compact `CLP1` binary wire format.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

/// Four-byte magic prefix for serialized multi-MIME clipboard bundles.
pub const WIRE_MAGIC: [u8; 4] = *b"CLP1";
/// Maximum distinct MIME offerings per clipboard entry.
pub const MAX_OFFERINGS: usize = 16;
/// Maximum byte length of a MIME type string.
pub const MAX_MIME_LEN: usize = 128;
/// Maximum serialized byte size of a single clipboard entry (4 MiB).
pub const MAX_ENTRY_BYTES: usize = 4 * 1024 * 1024;
/// Maximum history entries retained in RAM.
pub const MAX_HISTORY_ENTRIES: usize = 16;
/// Maximum total payload bytes retained across all history entries (16 MiB).
pub const MAX_HISTORY_TOTAL_BYTES: usize = 16 * 1024 * 1024;

/// Host-to-container clipboard visibility policy.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClipboardPolicy {
    /// Require explicit user approval before passing a CranOS clipboard generation into this container.
    #[default]
    Manual,
    /// Automatically expose new CranOS clipboard generations to this container.
    Auto,
}

impl ClipboardPolicy {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Manual => "manual",
            Self::Auto => "auto",
        }
    }

    pub const fn label(self) -> &'static str {
        match self {
            Self::Manual => "Manual",
            Self::Auto => "Auto",
        }
    }

    pub fn parse(s: &str) -> Option<Self> {
        if s.eq_ignore_ascii_case("manual") {
            Some(Self::Manual)
        } else if s.eq_ignore_ascii_case("auto") {
            Some(Self::Auto)
        } else {
            None
        }
    }
}

/// Validates a MIME type identifier (e.g. `text/plain;charset=utf-8`, `image/png`, `UTF8_STRING`).
pub fn is_valid_mime(mime: &str) -> bool {
    !mime.is_empty()
        && mime.len() <= MAX_MIME_LEN
        && mime
            .bytes()
            .all(|b| (0x21..=0x7E).contains(&b) && !b.is_ascii_control())
}

/// One MIME-typed data representation inside a clipboard entry.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MimeOffering {
    pub mime: String,
    pub data: Vec<u8>,
}

/// Borrowed MIME-typed data representation for zero-allocation `CLP1` wire serialization and decoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MimeOfferingRef<'a> {
    pub mime: &'a str,
    pub data: &'a [u8],
}

/// One immutable snapshot stored in CranOS's clipboard history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipboardEntry {
    pub generation: u64,
    pub source: String,
    pub source_binding: Option<u64>,
    pub timestamp_ns: u64,
    pub offerings: Vec<MimeOffering>,
}

fn short_mime_name(mime: &str) -> &str {
    if mime.starts_with("text/plain") || mime == "UTF8_STRING" {
        "text"
    } else if mime == "text/html" {
        "html"
    } else if mime == "text/uri-list" {
        "files"
    } else if let Some(img) = mime.strip_prefix("image/") {
        img
    } else {
        mime
    }
}

impl ClipboardEntry {
    /// Total raw payload bytes across all MIME representations.
    pub fn total_bytes(&self) -> usize {
        self.offerings.iter().map(|o| o.data.len()).sum()
    }

    /// Best UTF-8 text representation, if any text MIME offering is present.
    pub fn primary_text(&self) -> Option<&str> {
        const PREFERRED: [&str; 4] = [
            "text/plain;charset=utf-8",
            "UTF8_STRING",
            "text/plain",
            "text/uri-list",
        ];
        for wanted in PREFERRED {
            if let Some(off) = self.offerings.iter().find(|o| o.mime == wanted)
                && let Ok(s) = core::str::from_utf8(&off.data)
            {
                return Some(s);
            }
        }
        self.offerings.iter().find_map(|o| {
            if o.mime.starts_with("text/") {
                core::str::from_utf8(&o.data).ok()
            } else {
                None
            }
        })
    }

    /// Writes a short human-readable summary of offered MIME types into `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_mime_summary(&self, out: &mut String) {
        out.clear();
        let mut wrote_any = false;
        for (idx, o) in self.offerings.iter().enumerate() {
            let short = short_mime_name(&o.mime);
            let seen = self.offerings[..idx]
                .iter()
                .any(|prev| short_mime_name(&prev.mime) == short);
            if !seen {
                if wrote_any {
                    out.push_str(", ");
                }
                out.push_str(short);
                wrote_any = true;
            }
        }
    }

    /// Short human-readable summary of the offered MIME types.
    pub fn mime_summary(&self) -> String {
        let mut out = String::new();
        self.write_mime_summary(&mut out);
        out
    }

    /// Writes a single-line UI preview bounded to `max_chars` into `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_preview(&self, max_chars: usize, out: &mut String) {
        out.clear();
        if let Some(text) = self.primary_text() {
            let mut count = 0usize;
            for ch in text.chars() {
                if count >= max_chars {
                    out.push_str("...");
                    break;
                }
                let mapped = if ch == '\n' || ch == '\r' || ch == '\t' {
                    ' '
                } else if ch.is_control() {
                    continue;
                } else {
                    ch
                };
                out.push(mapped);
                count += 1;
            }
            let lead = out.len() - out.trim_start().len();
            let trail = out.len() - out.trim_end().len();
            if lead + trail < out.len() {
                out.truncate(out.len() - trail);
                if lead > 0 {
                    out.drain(..lead);
                }
                return;
            }
            out.clear();
        }
        let first_mime = self.offerings.first().map_or("binary", |o| o.mime.as_str());
        let bytes = self.total_bytes();
        out.push('[');
        out.push_str(first_mime);
        out.push_str(" \u{00B7} ");
        if bytes >= 1024 {
            push_usize_dec(out, bytes / 1024);
            out.push_str(" KiB]");
        } else {
            push_usize_dec(out, bytes);
            out.push_str(" B]");
        }
    }

    /// Single-line UI preview string bounded to `max_chars`.
    pub fn preview(&self, max_chars: usize) -> String {
        let mut out = String::new();
        self.write_preview(max_chars, &mut out);
        out
    }

    /// Serializes this entry into the caller's `out` buffer using `CLP1` binary wire format with
    /// zero heap allocations once `out` has capacity.
    pub fn encode_wire_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        encode_bundle_into(&self.offerings, out)
    }

    /// Serializes this entry into the `CLP1` binary wire format.
    pub fn encode_wire(&self) -> Result<Vec<u8>, &'static str> {
        encode_bundle(&self.offerings)
    }
}

fn validate_bundle_parts<'a, I>(count: usize, parts: I) -> Result<usize, &'static str>
where
    I: IntoIterator<Item = (&'a str, usize)>,
{
    if count == 0 || count > MAX_OFFERINGS {
        return Err("invalid clipboard offering count");
    }
    let mut total = 8usize;
    for (mime, data_len) in parts {
        if !is_valid_mime(mime) {
            return Err("invalid clipboard MIME type");
        }
        total = total
            .checked_add(6)
            .and_then(|n| n.checked_add(mime.len()))
            .and_then(|n| n.checked_add(data_len))
            .ok_or("clipboard bundle size overflow")?;
    }
    if total > MAX_ENTRY_BYTES {
        return Err("clipboard bundle exceeds 4 MiB limit");
    }
    Ok(total)
}

fn write_bundle_parts<'a, I>(count: usize, total: usize, parts: I, out: &mut Vec<u8>)
where
    I: IntoIterator<Item = (&'a str, &'a [u8])>,
{
    out.clear();
    out.reserve(total);
    out.extend_from_slice(&WIRE_MAGIC);
    out.extend_from_slice(&(count as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    for (mime, data) in parts {
        out.extend_from_slice(&(mime.len() as u16).to_le_bytes());
        out.extend_from_slice(&(data.len() as u32).to_le_bytes());
        out.extend_from_slice(mime.as_bytes());
        out.extend_from_slice(data);
    }
}

/// Encodes MIME offerings into caller-provided `out` in `CLP1` binary wire format with zero heap
/// allocations once `out` has capacity.
pub fn encode_bundle_into(
    offerings: &[MimeOffering],
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    let total = validate_bundle_parts(
        offerings.len(),
        offerings.iter().map(|o| (o.mime.as_str(), o.data.len())),
    )?;
    write_bundle_parts(
        offerings.len(),
        total,
        offerings
            .iter()
            .map(|o| (o.mime.as_str(), o.data.as_slice())),
        out,
    );
    Ok(())
}

/// Encodes borrowed MIME offerings into caller-provided `out` in `CLP1` binary wire format with
/// zero heap allocations once `out` has capacity.
pub fn encode_bundle_refs_into(
    offerings: &[MimeOfferingRef<'_>],
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    let total = validate_bundle_parts(
        offerings.len(),
        offerings.iter().map(|o| (o.mime, o.data.len())),
    )?;
    write_bundle_parts(
        offerings.len(),
        total,
        offerings.iter().map(|o| (o.mime, o.data)),
        out,
    );
    Ok(())
}

/// Encodes MIME offerings into the compact `CLP1` binary wire format.
///
/// Layout (little-endian):
/// - `[0..4]`: `"CLP1"`
/// - `[4..6]`: `u16` offering count (`1..=MAX_OFFERINGS`)
/// - `[6..8]`: `u16` reserved (`0`)
/// - repeated `count` times:
///   - `u16` `mime_len` (`1..=MAX_MIME_LEN`)
///   - `u32` `data_len`
///   - `[u8; mime_len]` MIME bytes
///   - `[u8; data_len]` raw payload bytes
pub fn encode_bundle(offerings: &[MimeOffering]) -> Result<Vec<u8>, &'static str> {
    let mut out = Vec::new();
    encode_bundle_into(offerings, &mut out)?;
    Ok(out)
}

fn decode_bundle_stack<'a>(
    raw: &'a [u8],
) -> Result<([MimeOfferingRef<'a>; MAX_OFFERINGS], usize), &'static str> {
    if raw.len() < 8 || raw.len() > MAX_ENTRY_BYTES || raw[0..4] != WIRE_MAGIC {
        return Err("invalid clipboard bundle header");
    }
    let count = u16::from_le_bytes([raw[4], raw[5]]) as usize;
    let reserved = u16::from_le_bytes([raw[6], raw[7]]);
    if reserved != 0 || count == 0 || count > MAX_OFFERINGS {
        return Err("invalid clipboard offering count");
    }
    let mut off = 8usize;
    let mut slots = [MimeOfferingRef {
        mime: "",
        data: &[],
    }; MAX_OFFERINGS];
    for idx in 0..count {
        if off + 6 > raw.len() {
            return Err("truncated clipboard offering header");
        }
        let mime_len = u16::from_le_bytes([raw[off], raw[off + 1]]) as usize;
        let data_len =
            u32::from_le_bytes([raw[off + 2], raw[off + 3], raw[off + 4], raw[off + 5]]) as usize;
        off += 6;
        let mime_end = off.checked_add(mime_len).ok_or("clipboard mime overflow")?;
        let data_end = mime_end
            .checked_add(data_len)
            .ok_or("clipboard data overflow")?;
        if data_end > raw.len() {
            return Err("truncated clipboard offering payload");
        }
        if raw[off..mime_end]
            .iter()
            .any(|&b| !(0x21..=0x7E).contains(&b))
            || mime_len == 0
            || mime_len > MAX_MIME_LEN
        {
            return Err("invalid clipboard MIME type");
        }
        let mime = core::str::from_utf8(&raw[off..mime_end]).map_err(|_| "non-utf8 mime")?;
        if slots[..idx].iter().any(|existing| existing.mime == mime) {
            return Err("duplicate clipboard MIME offering");
        }
        slots[idx] = MimeOfferingRef {
            mime,
            data: &raw[mime_end..data_end],
        };
        off = data_end;
    }
    if off != raw.len() {
        return Err("trailing bytes in clipboard bundle");
    }
    Ok((slots, count))
}

/// Stack-held decoded `CLP1` bundle of borrowed [`MimeOfferingRef`] entries requiring zero heap
/// allocations and releasing its borrow immediately when dropped.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DecodedBundleRefs<'a> {
    slots: [MimeOfferingRef<'a>; MAX_OFFERINGS],
    len: usize,
}

impl<'a> DecodedBundleRefs<'a> {
    /// Returns the decoded MIME offerings slice.
    pub fn as_slice(&self) -> &[MimeOfferingRef<'a>] {
        &self.slots[..self.len]
    }
}

impl<'a> core::ops::Deref for DecodedBundleRefs<'a> {
    type Target = [MimeOfferingRef<'a>];

    fn deref(&self) -> &Self::Target {
        self.as_slice()
    }
}

/// Decodes and validates a `CLP1` binary wire bundle onto the stack with zero heap allocations.
pub fn decode_bundle_refs(raw: &[u8]) -> Result<DecodedBundleRefs<'_>, &'static str> {
    let (slots, len) = decode_bundle_stack(raw)?;
    Ok(DecodedBundleRefs { slots, len })
}

/// Decodes and validates a `CLP1` binary wire bundle into borrowed slices in `out`, performing
/// zero heap allocations once `out` has capacity.
pub fn decode_bundle_into<'a>(
    raw: &'a [u8],
    out: &mut Vec<MimeOfferingRef<'a>>,
) -> Result<(), &'static str> {
    out.clear();
    let (slots, count) = decode_bundle_stack(raw)?;
    out.extend_from_slice(&slots[..count]);
    Ok(())
}

/// Decodes and validates a `CLP1` binary wire bundle.
pub fn decode_bundle(raw: &[u8]) -> Result<Vec<MimeOffering>, &'static str> {
    let (slots, count) = decode_bundle_stack(raw)?;
    let mut out = Vec::with_capacity(count);
    for slot in &slots[..count] {
        out.push(MimeOffering {
            mime: String::from(slot.mime),
            data: slot.data.to_vec(),
        });
    }
    Ok(out)
}

/// Bounded in-memory clipboard history shared across CranOS native apps and containers.
#[derive(Clone, Debug, Default)]
pub struct ClipboardHistory {
    next_gen: u64,
    entries: Vec<ClipboardEntry>,
}

impl ClipboardHistory {
    pub const fn new() -> Self {
        Self {
            next_gen: 0,
            entries: Vec::new(),
        }
    }

    /// Current active clipboard generation (`0` when empty).
    pub fn current_generation(&self) -> u64 {
        self.entries.first().map_or(0, |e| e.generation)
    }

    /// Active clipboard entry (most recent or explicitly selected).
    pub fn current(&self) -> Option<&ClipboardEntry> {
        self.entries.first()
    }

    /// All history entries ordered newest-first.
    pub fn entries(&self) -> &[ClipboardEntry] {
        &self.entries
    }

    fn front_matches_plain_text(&self, raw: &[u8]) -> bool {
        self.entries.first().is_some_and(|front| {
            front.offerings.len() == 2
                && front.offerings[0].mime == "text/plain;charset=utf-8"
                && front.offerings[0].data == raw
                && front.offerings[1].mime == "text/plain"
                && front.offerings[1].data == raw
        })
    }

    fn insert_front_recycled(
        &mut self,
        source: &str,
        source_binding: Option<u64>,
        timestamp_ns: u64,
        count: usize,
        mut fill_slot: impl FnMut(usize, &mut String, &mut Vec<u8>),
    ) {
        self.next_gen = self.next_gen.saturating_add(1);
        let mut entry = if self.entries.len() >= MAX_HISTORY_ENTRIES {
            let mut old = self.entries.pop().unwrap();
            while self.entries.len() >= MAX_HISTORY_ENTRIES {
                let _ = self.entries.pop();
            }
            old.source.clear();
            old.source.push_str(source);
            old.source_binding = source_binding;
            old.timestamp_ns = timestamp_ns;
            old.generation = self.next_gen;
            old
        } else {
            ClipboardEntry {
                generation: self.next_gen,
                source: String::from(source),
                source_binding,
                timestamp_ns,
                offerings: Vec::with_capacity(count),
            }
        };
        for idx in 0..count {
            if idx < entry.offerings.len() {
                let slot = &mut entry.offerings[idx];
                slot.mime.clear();
                slot.data.clear();
                fill_slot(idx, &mut slot.mime, &mut slot.data);
            } else {
                let mut mime = String::new();
                let mut data = Vec::new();
                fill_slot(idx, &mut mime, &mut data);
                entry.offerings.push(MimeOffering { mime, data });
            }
        }
        entry.offerings.truncate(count);
        self.entries.insert(0, entry);
        self.enforce_limits();
    }

    fn insert_front_entry(&mut self, mut entry: ClipboardEntry) {
        self.next_gen = self.next_gen.saturating_add(1);
        entry.generation = self.next_gen;
        while self.entries.len() >= MAX_HISTORY_ENTRIES {
            self.entries.pop();
        }
        self.entries.insert(0, entry);
        self.enforce_limits();
    }

    /// Pushes a validated multi-MIME entry onto the front of the history ring.
    ///
    /// Deduplicates identical consecutive offerings (preserving the existing generation so
    /// repeated polls or duplicate copies never spam history or re-trigger approval prompts).
    pub fn push_offerings(
        &mut self,
        source: String,
        source_binding: Option<u64>,
        timestamp_ns: u64,
        offerings: Vec<MimeOffering>,
    ) -> Result<u64, &'static str> {
        validate_bundle_parts(
            offerings.len(),
            offerings.iter().map(|o| (o.mime.as_str(), o.data.len())),
        )?;
        if let Some(front) = self.entries.first()
            && front.offerings == offerings
        {
            return Ok(front.generation);
        }
        self.insert_front_entry(ClipboardEntry {
            generation: 0,
            source,
            source_binding,
            timestamp_ns,
            offerings,
        });
        Ok(self.next_gen)
    }

    /// Pushes borrowed multi-MIME offerings when they differ from the front entry, performing
    /// zero heap allocations when identical. Returns `(generation, changed)`.
    pub fn push_offering_refs_if_changed(
        &mut self,
        source: &str,
        source_binding: Option<u64>,
        timestamp_ns: u64,
        offerings: &[MimeOfferingRef<'_>],
    ) -> Result<(u64, bool), &'static str> {
        validate_bundle_parts(
            offerings.len(),
            offerings.iter().map(|o| (o.mime, o.data.len())),
        )?;
        if let Some(front) = self.entries.first()
            && front.offerings.len() == offerings.len()
            && front
                .offerings
                .iter()
                .zip(offerings)
                .all(|(a, b)| a.mime == b.mime && a.data == b.data)
        {
            return Ok((front.generation, false));
        }
        self.insert_front_recycled(
            source,
            source_binding,
            timestamp_ns,
            offerings.len(),
            |idx, mime_out, data_out| {
                let o = offerings[idx];
                mime_out.push_str(o.mime);
                data_out.extend_from_slice(o.data);
            },
        );
        Ok((self.next_gen, true))
    }

    fn insert_plain_text(
        &mut self,
        make_source: impl FnOnce() -> String,
        timestamp_ns: u64,
        raw: &[u8],
    ) -> Result<(u64, bool), &'static str> {
        validate_bundle_parts(
            2,
            [
                ("text/plain;charset=utf-8", raw.len()),
                ("text/plain", raw.len()),
            ],
        )?;
        if self.front_matches_plain_text(raw) {
            return Ok((self.entries[0].generation, false));
        }
        if self.entries.len() >= MAX_HISTORY_ENTRIES {
            let source = make_source();
            self.insert_front_recycled(
                &source,
                None,
                timestamp_ns,
                2,
                |idx, mime_out, data_out| {
                    mime_out.push_str(if idx == 0 {
                        "text/plain;charset=utf-8"
                    } else {
                        "text/plain"
                    });
                    data_out.extend_from_slice(raw);
                },
            );
            return Ok((self.next_gen, true));
        }
        let offerings = vec![
            MimeOffering {
                mime: String::from("text/plain;charset=utf-8"),
                data: raw.to_vec(),
            },
            MimeOffering {
                mime: String::from("text/plain"),
                data: raw.to_vec(),
            },
        ];
        self.insert_front_entry(ClipboardEntry {
            generation: 0,
            source: make_source(),
            source_binding: None,
            timestamp_ns,
            offerings,
        });
        Ok((self.next_gen, true))
    }

    /// Sets plain UTF-8 text from native CranOS apps (advertising `text/plain;charset=utf-8` and
    /// `text/plain`) with zero heap allocations when identical to the front entry. Returns
    /// `(generation, changed)`.
    pub fn set_text_if_changed(
        &mut self,
        source: &str,
        timestamp_ns: u64,
        text: &str,
    ) -> Result<(u64, bool), &'static str> {
        self.insert_plain_text(|| String::from(source), timestamp_ns, text.as_bytes())
    }

    /// Convenience helper for plain UTF-8 text from native CranOS apps (advertises both
    /// `text/plain;charset=utf-8` and `text/plain` so every Wayland and X11 client accepts it).
    pub fn set_text(
        &mut self,
        source: String,
        timestamp_ns: u64,
        text: &str,
    ) -> Result<u64, &'static str> {
        self.insert_plain_text(|| source, timestamp_ns, text.as_bytes())
            .map(|(generation, _)| generation)
    }

    /// Promotes an older history entry to be the current active clipboard with a fresh generation
    /// (allowing the user to paste an older item into CranOS or approve it for a container).
    pub fn select_generation(&mut self, generation: u64, now_ns: u64) -> Option<u64> {
        let pos = self
            .entries
            .iter()
            .position(|e| e.generation == generation)?;
        let mut entry = self.entries.remove(pos);
        self.next_gen = self.next_gen.saturating_add(1);
        entry.generation = self.next_gen;
        entry.source_binding = None;
        entry.timestamp_ns = now_ns;
        let new_gen = entry.generation;
        self.entries.insert(0, entry);
        Some(new_gen)
    }

    /// Removes one history entry by generation.
    pub fn remove(&mut self, generation: u64) -> bool {
        let before = self.entries.len();
        self.entries.retain(|e| e.generation != generation);
        self.entries.len() != before
    }

    /// Clears all clipboard history entries.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    fn enforce_limits(&mut self) {
        while self.entries.len() > MAX_HISTORY_ENTRIES {
            self.entries.pop();
        }
        while self.entries.len() > 1 {
            let total: usize = self.entries.iter().map(ClipboardEntry::total_bytes).sum();
            if total <= MAX_HISTORY_TOTAL_BYTES {
                break;
            }
            self.entries.pop();
        }
    }
}

/// Per-container gate enforcing Manual approval vs Auto host-to-container clipboard sync.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContainerClipboardGate {
    pub policy: ClipboardPolicy,
    pub approved_gen: u64,
    pub last_delivered_gen: u64,
    pub last_exported_gen: u64,
}

impl ContainerClipboardGate {
    pub const fn new(policy: ClipboardPolicy) -> Self {
        Self {
            policy,
            approved_gen: 0,
            last_delivered_gen: 0,
            last_exported_gen: 0,
        }
    }

    /// Records that this container itself just exported `gen` to CranOS so we never echo it back.
    pub fn note_exported(&mut self, generation: u64) {
        self.last_exported_gen = generation;
        self.last_delivered_gen = generation;
    }

    /// Approves the entry `shown` for delivery to this container. `host_gen` is the newest entry.
    /// The user saw another content if the two differ.
    pub fn approve(&mut self, shown: u64, host_gen: u64) -> Result<(), &'static str> {
        if host_gen == 0 {
            return Err("The clipboard is empty");
        }
        if shown != host_gen {
            return Err("The clipboard changed. Check it and approve again");
        }
        self.approved_gen = host_gen;
        if self.last_delivered_gen == host_gen {
            // Allow explicit re-send if the user clicks Paste Clip again.
            self.last_delivered_gen = 0;
        }
        Ok(())
    }

    /// Switches live clipboard policy for this container.
    pub fn set_policy(&mut self, policy: ClipboardPolicy) {
        self.policy = policy;
    }

    /// Returns the host clipboard generation that the guest may read right now, if any.
    pub fn pending_delivery(&self, host_gen: u64) -> Option<u64> {
        if host_gen == 0 || host_gen == self.last_delivered_gen {
            return None;
        }
        match self.policy {
            ClipboardPolicy::Auto => {
                if host_gen == self.last_exported_gen {
                    None
                } else {
                    Some(host_gen)
                }
            }
            ClipboardPolicy::Manual => {
                if self.approved_gen == host_gen {
                    Some(host_gen)
                } else {
                    None
                }
            }
        }
    }

    /// Marks `generation` as fully read and installed inside the guest compositor.
    pub fn mark_delivered(&mut self, generation: u64) {
        if generation > 0 {
            self.last_delivered_gen = generation;
        }
    }

    /// True when the host has a newer clipboard entry waiting for explicit manual approval
    /// before entering this container (used to highlight the `Paste Clip` header button).
    pub fn needs_manual_approval(&self, host_gen: u64) -> bool {
        self.policy == ClipboardPolicy::Manual
            && host_gen > 0
            && self.approved_gen != host_gen
            && self.last_exported_gen != host_gen
    }
}

fn push_usize_dec(out: &mut String, mut v: usize) {
    let mut digits = [0u8; 20];
    let mut len = 0usize;
    if v == 0 {
        out.push('0');
        return;
    }
    while v > 0 {
        digits[len] = b'0' + (v % 10) as u8;
        v /= 10;
        len += 1;
    }
    for i in (0..len).rev() {
        out.push(digits[i] as char);
    }
}

#[cfg(test)]
#[path = "tests/clipboard_tests.rs"]
mod tests;
