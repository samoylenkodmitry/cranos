use core::str;

use crate::shader_handles::fnv1a64;

use super::focus::{AlertUrgency, FocusError, IncomingNotification};

/// Maximum sender identifiers tracked simultaneously in fixed token-bucket memory.
pub const MAX_TRACKED_SENDERS: usize = 32;
/// Maximum muted sender hashes stored in fixed policy state and `CRNDND01`.
pub const MAX_MUTED_SENDERS: usize = 32;
/// Maximum queued notifications retained concurrently in the fixed inline inbox ring.
pub const MAX_INBOX_ITEMS: usize = 32;
/// Maximum UTF-8 byte capacity copied inline for a sender identifier.
pub const MAX_SENDER_BYTES: usize = 32;
/// Maximum UTF-8 byte capacity copied inline for a collapse key.
pub const MAX_COLLAPSE_BYTES: usize = 32;
/// Maximum UTF-8 byte capacity copied inline for a notification title.
pub const MAX_TITLE_BYTES: usize = 48;
/// Default per-sender burst capacity before anti-spam token-bucket rate limiting kicks in.
pub const DEFAULT_BURST_TOKENS: u16 = 8;
/// Default per-token refill interval (`750 ms` = `750_000 us`).
pub const DEFAULT_REFILL_INTERVAL_US: u64 = 750_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct InlineText<const N: usize> {
    len: u8,
    bytes: [u8; N],
}

impl<const N: usize> InlineText<N> {
    pub const fn empty() -> Self {
        Self {
            len: 0,
            bytes: [0; N],
        }
    }

    pub fn from_truncated(src: &str) -> Self {
        let mut out = Self::empty();
        let raw = src.as_bytes();
        let mut take = raw.len().min(N);
        while take > 0 && !src.is_char_boundary(take) {
            take -= 1;
        }
        out.bytes[..take].copy_from_slice(&raw[..take]);
        out.len = take as u8;
        out
    }

    pub fn as_str(&self) -> &str {
        let n = (self.len as usize).min(N);
        str::from_utf8(&self.bytes[..n]).unwrap_or("")
    }
}

/// Per-sender anti-spam token bucket configuration.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SenderQuotaConfig {
    /// Maximum immediate burst notifications allowed before throttling (`1..=64`).
    pub burst_tokens: u16,
    /// Interval between consecutive token refills in microseconds (`50_000..=60_000_000`).
    pub refill_interval_us: u64,
}

impl Default for SenderQuotaConfig {
    fn default() -> Self {
        Self {
            burst_tokens: DEFAULT_BURST_TOKENS,
            refill_interval_us: DEFAULT_REFILL_INTERVAL_US,
        }
    }
}

impl SenderQuotaConfig {
    /// Validates quota limits cleanly.
    pub fn validate(self) -> Result<(), FocusError> {
        if !(1..=64).contains(&self.burst_tokens) {
            return Err(FocusError::InvalidQuotaConfig(
                "burst_tokens must be in 1..=64",
            ));
        }
        if !(50_000..=60_000_000).contains(&self.refill_interval_us) {
            return Err(FocusError::InvalidQuotaConfig(
                "refill_interval_us must be in 50_000..=60_000_000",
            ));
        }
        Ok(())
    }
}

#[derive(Clone, Copy, Debug)]
struct SenderBucketSlot {
    sender_hash: u64,
    milli_tokens: u64,
    last_refill_us: u64,
    last_seen_us: u64,
    drops: u64,
}

#[derive(Clone, Copy, Debug)]
pub(crate) struct SenderBucketTable {
    config: SenderQuotaConfig,
    slots: [Option<SenderBucketSlot>; MAX_TRACKED_SENDERS],
}

impl SenderBucketTable {
    pub const fn new(config: SenderQuotaConfig) -> Self {
        Self {
            config,
            slots: [None; MAX_TRACKED_SENDERS],
        }
    }

    pub const fn config(&self) -> SenderQuotaConfig {
        self.config
    }

    pub fn set_config(&mut self, config: SenderQuotaConfig) -> Result<(), FocusError> {
        config.validate()?;
        self.config = config;
        let max_milli = u64::from(config.burst_tokens) * 1_000;
        for slot in self.slots.iter_mut().flatten() {
            slot.milli_tokens = slot.milli_tokens.min(max_milli);
        }
        Ok(())
    }

    /// Consumes 1 token for `sender_hash` at `now_us`; returns `true` if allowed, `false` if throttled.
    pub fn try_consume(&mut self, sender_hash: u64, now_us: u64) -> bool {
        let cap_milli = u64::from(self.config.burst_tokens) * 1_000;
        let slot_idx = self.find_or_evict_slot(sender_hash, now_us, cap_milli);
        let slot = self.slots[slot_idx]
            .as_mut()
            .expect("find_or_evict_slot guarantees occupied slot");

        let elapsed = now_us.saturating_sub(slot.last_refill_us);
        if elapsed > 0 {
            let gained_milli = elapsed
                .saturating_mul(1_000)
                .checked_div(self.config.refill_interval_us)
                .unwrap_or(0);
            if gained_milli > 0 {
                slot.milli_tokens = slot
                    .milli_tokens
                    .saturating_add(gained_milli)
                    .min(cap_milli);
                let consumed_elapsed =
                    gained_milli.saturating_mul(self.config.refill_interval_us) / 1_000;
                slot.last_refill_us = slot.last_refill_us.saturating_add(consumed_elapsed);
            }
        }
        slot.last_seen_us = now_us;

        if slot.milli_tokens >= 1_000 {
            slot.milli_tokens -= 1_000;
            true
        } else {
            slot.drops = slot.drops.saturating_add(1);
            false
        }
    }

    fn find_or_evict_slot(&mut self, sender_hash: u64, now_us: u64, cap_milli: u64) -> usize {
        let mut free_idx: Option<usize> = None;
        let mut lru_idx = 0usize;
        let mut lru_ts = u64::MAX;
        for (idx, maybe) in self.slots.iter().enumerate() {
            match maybe {
                Some(s) if s.sender_hash == sender_hash => return idx,
                Some(s) if s.last_seen_us < lru_ts => {
                    lru_ts = s.last_seen_us;
                    lru_idx = idx;
                }
                None if free_idx.is_none() => free_idx = Some(idx),
                _ => {}
            }
        }
        let target = free_idx.unwrap_or(lru_idx);
        self.slots[target] = Some(SenderBucketSlot {
            sender_hash,
            milli_tokens: cap_milli,
            last_refill_us: now_us,
            last_seen_us: now_us,
            drops: 0,
        });
        target
    }
}

/// Fixed inline representation of one unread notification queued or surfaced in the inbox.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InboxEntry {
    /// Monotonic sequence number of the entry's latest update.
    pub seq: u64,
    /// FNV-1a 64-bit hash of the logical sender identifier.
    pub sender_hash: u64,
    /// FNV-1a 64-bit hash of the collapse key (`0` when unkeyed).
    pub collapse_hash: u64,
    sender: InlineText<MAX_SENDER_BYTES>,
    collapse_key: InlineText<MAX_COLLAPSE_BYTES>,
    title: InlineText<MAX_TITLE_BYTES>,
    /// Validated urgency tier.
    pub urgency: AlertUrgency,
    /// `true` if private body content was withheld/redacted at delivery.
    pub body_redacted: bool,
    /// Timestamp in microseconds of latest creation or in-place collapse update.
    pub timestamp_us: u64,
    /// Number of additional notifications coalesced into this slot (`0` if unique).
    pub coalesce_count: u32,
}

impl InboxEntry {
    /// Sender string slice stored inline.
    pub fn sender(&self) -> &str {
        self.sender.as_str()
    }

    /// Collapse key slice (`""` if unkeyed).
    pub fn collapse_key(&self) -> &str {
        self.collapse_key.as_str()
    }

    /// Summary title slice.
    pub fn title(&self) -> &str {
        self.title.as_str()
    }
}

/// Fixed-size summary snapshot of queued inbox entries.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct InboxSummary {
    /// Active unread entries currently retained (`<= MAX_INBOX_ITEMS`).
    pub count: usize,
    /// Cumulative notifications merged in place via collapse keys.
    pub coalesced_updates: u64,
    /// Oldest entries evicted after reaching fixed 32-entry capacity.
    pub evicted_oldest: u64,
}

#[derive(Clone, Debug)]
pub(crate) struct InboxQueue {
    slots: [Option<InboxEntry>; MAX_INBOX_ITEMS],
    next_seq: u64,
    coalesced_updates: u64,
    evicted_oldest: u64,
}

impl Default for InboxQueue {
    fn default() -> Self {
        Self::new()
    }
}

impl InboxQueue {
    pub const fn new() -> Self {
        Self {
            slots: [None; MAX_INBOX_ITEMS],
            next_seq: 1,
            coalesced_updates: 0,
            evicted_oldest: 0,
        }
    }

    /// Inserts or collapse-updates an entry with ZERO heap allocation.
    /// Returns `true` when updated an existing collapse-key entry in place.
    pub fn record(
        &mut self,
        msg: &IncomingNotification<'_>,
        sender_hash: u64,
        urgency: AlertUrgency,
        body_redacted: bool,
    ) -> bool {
        let collapse_hash = if msg.collapse_key.is_empty() {
            0
        } else {
            fnv1a64(msg.collapse_key.as_bytes()).max(1)
        };

        if collapse_hash != 0 {
            for slot in self.slots.iter_mut().flatten() {
                if slot.sender_hash == sender_hash && slot.collapse_hash == collapse_hash {
                    slot.seq = self.next_seq;
                    self.next_seq = self.next_seq.saturating_add(1);
                    slot.title = InlineText::from_truncated(msg.title);
                    slot.urgency = urgency;
                    slot.body_redacted = body_redacted;
                    slot.timestamp_us = msg.timestamp_us;
                    slot.coalesce_count = slot.coalesce_count.saturating_add(1);
                    self.coalesced_updates = self.coalesced_updates.saturating_add(1);
                    return true;
                }
            }
        }

        let entry = InboxEntry {
            seq: self.next_seq,
            sender_hash,
            collapse_hash,
            sender: InlineText::from_truncated(msg.sender_id),
            collapse_key: InlineText::from_truncated(msg.collapse_key),
            title: InlineText::from_truncated(msg.title),
            urgency,
            body_redacted,
            timestamp_us: msg.timestamp_us,
            coalesce_count: 0,
        };
        self.next_seq = self.next_seq.saturating_add(1);

        let mut free_idx: Option<usize> = None;
        let mut oldest_idx = 0usize;
        let mut oldest_seq = u64::MAX;
        for (idx, maybe) in self.slots.iter().enumerate() {
            match maybe {
                None if free_idx.is_none() => free_idx = Some(idx),
                Some(existing) if existing.seq < oldest_seq => {
                    oldest_seq = existing.seq;
                    oldest_idx = idx;
                }
                _ => {}
            }
        }
        let dst = match free_idx {
            Some(i) => i,
            None => {
                self.evicted_oldest = self.evicted_oldest.saturating_add(1);
                oldest_idx
            }
        };
        self.slots[dst] = Some(entry);
        false
    }

    pub fn len(&self) -> usize {
        self.slots.iter().filter(|s| s.is_some()).count()
    }

    pub fn find_by_collapse(&self, sender_hash: u64, collapse_key: &str) -> Option<&InboxEntry> {
        if collapse_key.is_empty() {
            return None;
        }
        let collapse_hash = fnv1a64(collapse_key.as_bytes()).max(1);
        self.slots
            .iter()
            .flatten()
            .find(|e| e.sender_hash == sender_hash && e.collapse_hash == collapse_hash)
    }

    pub fn clear(&mut self) {
        self.slots = [None; MAX_INBOX_ITEMS];
    }

    pub fn summary(&self) -> InboxSummary {
        InboxSummary {
            count: self.len(),
            coalesced_updates: self.coalesced_updates,
            evicted_oldest: self.evicted_oldest,
        }
    }
}
