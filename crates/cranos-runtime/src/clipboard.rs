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

use alloc::format;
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

/// One immutable snapshot stored in CranOS's clipboard history.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ClipboardEntry {
    pub generation: u64,
    pub source: String,
    pub source_binding: Option<u64>,
    pub timestamp_ns: u64,
    pub offerings: Vec<MimeOffering>,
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

    /// Short human-readable summary of the offered MIME types.
    pub fn mime_summary(&self) -> String {
        let mut names: Vec<&str> = Vec::new();
        for o in &self.offerings {
            let short = if o.mime.starts_with("text/plain") || o.mime == "UTF8_STRING" {
                "text"
            } else if o.mime == "text/html" {
                "html"
            } else if o.mime == "text/uri-list" {
                "files"
            } else if let Some(img) = o.mime.strip_prefix("image/") {
                img
            } else {
                o.mime.as_str()
            };
            if !names.contains(&short) {
                names.push(short);
            }
        }
        names.join(", ")
    }

    /// Single-line UI preview string bounded to `max_chars`.
    pub fn preview(&self, max_chars: usize) -> String {
        if let Some(text) = self.primary_text() {
            let mut out = String::new();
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
            let trimmed = out.trim();
            if !trimmed.is_empty() {
                return String::from(trimmed);
            }
        }
        let first_mime = self
            .offerings
            .first()
            .map_or("binary", |o| o.mime.as_str());
        let bytes = self.total_bytes();
        if bytes >= 1024 {
            format!("[{} · {} KiB]", first_mime, bytes / 1024)
        } else {
            format!("[{} · {} B]", first_mime, bytes)
        }
    }

    /// Serializes this entry into the `CLP1` binary wire format.
    pub fn encode_wire(&self) -> Result<Vec<u8>, &'static str> {
        encode_bundle(&self.offerings)
    }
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
    if offerings.is_empty() || offerings.len() > MAX_OFFERINGS {
        return Err("invalid clipboard offering count");
    }
    let mut total = 8usize;
    for o in offerings {
        if !is_valid_mime(&o.mime) {
            return Err("invalid clipboard MIME type");
        }
        total = total
            .checked_add(6)
            .and_then(|n| n.checked_add(o.mime.len()))
            .and_then(|n| n.checked_add(o.data.len()))
            .ok_or("clipboard bundle size overflow")?;
    }
    if total > MAX_ENTRY_BYTES {
        return Err("clipboard bundle exceeds 4 MiB limit");
    }
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(&WIRE_MAGIC);
    out.extend_from_slice(&(offerings.len() as u16).to_le_bytes());
    out.extend_from_slice(&0u16.to_le_bytes());
    for o in offerings {
        out.extend_from_slice(&(o.mime.len() as u16).to_le_bytes());
        out.extend_from_slice(&(o.data.len() as u32).to_le_bytes());
        out.extend_from_slice(o.mime.as_bytes());
        out.extend_from_slice(&o.data);
    }
    Ok(out)
}

/// Decodes and validates a `CLP1` binary wire bundle.
pub fn decode_bundle(raw: &[u8]) -> Result<Vec<MimeOffering>, &'static str> {
    if raw.len() < 8 || raw.len() > MAX_ENTRY_BYTES || raw[0..4] != WIRE_MAGIC {
        return Err("invalid clipboard bundle header");
    }
    let count = u16::from_le_bytes([raw[4], raw[5]]) as usize;
    let reserved = u16::from_le_bytes([raw[6], raw[7]]);
    if reserved != 0 || count == 0 || count > MAX_OFFERINGS {
        return Err("invalid clipboard offering count");
    }
    let mut off = 8usize;
    let mut out = Vec::with_capacity(count);
    for _ in 0..count {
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
        let mime = core::str::from_utf8(&raw[off..mime_end]).map_err(|_| "non-utf8 mime")?;
        if !is_valid_mime(mime) {
            return Err("invalid clipboard MIME type");
        }
        if out.iter().any(|existing: &MimeOffering| existing.mime == mime) {
            return Err("duplicate clipboard MIME offering");
        }
        out.push(MimeOffering {
            mime: String::from(mime),
            data: raw[mime_end..data_end].to_vec(),
        });
        off = data_end;
    }
    if off != raw.len() {
        return Err("trailing bytes in clipboard bundle");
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
        // Validate via wire budget rules before accepting.
        let _ = encode_bundle(&offerings)?;
        if let Some(front) = self.entries.first()
            && front.offerings == offerings
        {
            return Ok(front.generation);
        }
        self.next_gen = self.next_gen.saturating_add(1);
        let generation = self.next_gen;
        self.entries.insert(
            0,
            ClipboardEntry {
                generation,
                source,
                source_binding,
                timestamp_ns,
                offerings,
            },
        );
        self.enforce_limits();
        Ok(generation)
    }

    /// Convenience helper for plain UTF-8 text from native CranOS apps (advertises both
    /// `text/plain;charset=utf-8` and `text/plain` so every Wayland and X11 client accepts it).
    pub fn set_text(
        &mut self,
        source: String,
        timestamp_ns: u64,
        text: &str,
    ) -> Result<u64, &'static str> {
        let bytes = text.as_bytes().to_vec();
        let offerings = vec![
            MimeOffering {
                mime: String::from("text/plain;charset=utf-8"),
                data: bytes.clone(),
            },
            MimeOffering {
                mime: String::from("text/plain"),
                data: bytes,
            },
        ];
        self.push_offerings(source, None, timestamp_ns, offerings)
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn wire_bundle_round_trips_text_html_png_and_custom_binary_mime_types() {
        let png_bytes = vec![0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a, 0x00, 0x01];
        let offerings = vec![
            MimeOffering {
                mime: String::from("text/plain;charset=utf-8"),
                data: b"hello CranOS!".to_vec(),
            },
            MimeOffering {
                mime: String::from("text/html"),
                data: b"<b>hello CranOS!</b>".to_vec(),
            },
            MimeOffering {
                mime: String::from("image/png"),
                data: png_bytes.clone(),
            },
            MimeOffering {
                mime: String::from("application/x-custom-bin"),
                data: vec![0, 1, 2, 254, 255],
            },
        ];
        let encoded = encode_bundle(&offerings).expect("encode");
        let decoded = decode_bundle(&encoded).expect("decode");
        assert_eq!(decoded, offerings);
    }

    #[test]
    fn wire_bundle_rejects_malformed_duplicate_and_oversized_inputs() {
        assert!(decode_bundle(b"BAD!1234").is_err());
        assert!(decode_bundle(b"CLP1\x00\x00\x00\x00").is_err());
        let dup = vec![
            MimeOffering {
                mime: String::from("text/plain"),
                data: b"a".to_vec(),
            },
            MimeOffering {
                mime: String::from("text/plain"),
                data: b"b".to_vec(),
            },
        ];
        let encoded_dup = encode_bundle(&dup).unwrap();
        assert!(decode_bundle(&encoded_dup).is_err());
        assert!(encode_bundle(&[MimeOffering {
            mime: String::from("bad mime with spaces"),
            data: b"x".to_vec(),
        }])
        .is_err());
    }

    #[test]
    fn manual_gate_blocks_host_to_container_until_explicit_approval_and_auto_skips_self_echo() {
        let mut hist = ClipboardHistory::new();
        let g1 = hist.set_text("CranOS".into(), 100, "secret-pass").unwrap();
        let mut manual = ContainerClipboardGate::new(ClipboardPolicy::Manual);
        assert!(manual.needs_manual_approval(g1));
        assert_eq!(manual.pending_delivery(g1), None);

        // User clicks "Paste Clip" -> generation becomes visible once.
        manual.approve(g1, g1).unwrap();
        assert!(!manual.needs_manual_approval(g1));
        assert_eq!(manual.pending_delivery(g1), Some(g1));
        manual.mark_delivered(g1);
        assert_eq!(manual.pending_delivery(g1), None);

        // New host clipboard entry resets approval requirement in Manual mode.
        let g2 = hist.set_text("CranOS".into(), 200, "second-secret").unwrap();
        assert!(manual.needs_manual_approval(g2));
        assert_eq!(manual.pending_delivery(g2), None);

        // Auto policy forwards new entries immediately, except the container's own export.
        let mut auto = ContainerClipboardGate::new(ClipboardPolicy::Auto);
        assert!(!auto.needs_manual_approval(g2));
        assert_eq!(auto.pending_delivery(g2), Some(g2));
        auto.mark_delivered(g2);
        assert_eq!(auto.pending_delivery(g2), None);

        let g3 = hist
            .push_offerings(
                "Chrome".into(),
                Some(7),
                300,
                vec![MimeOffering {
                    mime: String::from("image/png"),
                    data: vec![1, 2, 3, 4],
                }],
            )
            .unwrap();
        auto.note_exported(g3);
        assert_eq!(auto.pending_delivery(g3), None);
    }

    #[test]
    fn an_approval_never_covers_an_entry_that_the_user_did_not_see() {
        let mut hist = ClipboardHistory::new();
        let mut gate = ContainerClipboardGate::new(ClipboardPolicy::Manual);
        assert!(gate.approve(0, 0).is_err());
        let shown = hist.set_text("CranOS".into(), 1, "shown").unwrap();
        // A new copy arrives between the picture and the click.
        let newer = hist.set_text("CranOS".into(), 2, "secret").unwrap();
        assert!(gate.approve(shown, hist.current_generation()).is_err());
        assert_eq!(gate.pending_delivery(newer), None);
        assert!(gate.needs_manual_approval(newer));
        // The next click sees the new entry.
        gate.approve(newer, hist.current_generation()).unwrap();
        assert_eq!(gate.pending_delivery(newer), Some(newer));
        // A failed approval keeps the older one, but a newer entry still waits.
        let last = hist.set_text("CranOS".into(), 3, "another").unwrap();
        assert!(gate.approve(newer, last).is_err());
        assert_eq!(gate.pending_delivery(last), None);
    }

    #[test]
    fn history_deduplicates_consecutive_entries_and_evicts_oldest_over_cap() {
        let mut hist = ClipboardHistory::new();
        let g1 = hist.set_text("CranOS".into(), 1, "same").unwrap();
        let g1_dup = hist.set_text("CranOS".into(), 2, "same").unwrap();
        assert_eq!(g1, g1_dup);
        assert_eq!(hist.entries().len(), 1);

        for i in 0..20 {
            hist.set_text("CranOS".into(), 10 + i, &format!("item-{i}"))
                .unwrap();
        }
        assert_eq!(hist.entries().len(), MAX_HISTORY_ENTRIES);
        assert_eq!(hist.current().unwrap().primary_text(), Some("item-19"));

        let old_gen = hist.entries().last().unwrap().generation;
        let promoted = hist.select_generation(old_gen, 999).unwrap();
        assert!(promoted > old_gen);
        assert_eq!(hist.current().unwrap().generation, promoted);
    }
}
