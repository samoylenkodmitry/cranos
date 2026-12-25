#![forbid(unsafe_code)]

//! Context-aware Focus / Do-Not-Disturb policy, VR/fullscreen banner suppression,
//! container anti-spam rate limiting & collapse-key coalescing, unforgeable privacy indicators,
//! and CRC32-authenticated `CRNDND01` policy persistence.

mod focus;
mod persistence;
mod policy;
mod privacy;
mod quota_inbox;

pub use focus::{
    AlertUrgency, DeliveryDecision, DesktopContext, FocusError, FocusMode, IncomingNotification,
    NotificationDecision, NotificationOrigin, QuietHoursWindow,
};
pub use persistence::{
    DND_POLICY_MAGIC, DND_POLICY_VERSION, DND_POLICY_WIRE_BYTES, NotificationDndPersistedPolicy,
    NotificationDndSelftestReport, decode_dnd_policy, decode_dnd_policy_or_default,
    encode_dnd_policy, run_selftest,
};
pub use policy::NotificationDndEngine;
pub use privacy::{
    MAX_PRIVACY_LEASES, PrivacyActivityKind, PrivacyError, PrivacyHolder, PrivacyIndicatorSnapshot,
    PrivacyIndicatorTracker, PrivacyLease, PrivacyLeaseId,
};
pub use quota_inbox::{
    DEFAULT_BURST_TOKENS, DEFAULT_REFILL_INTERVAL_US, InboxEntry, InboxSummary, MAX_COLLAPSE_BYTES,
    MAX_INBOX_ITEMS, MAX_MUTED_SENDERS, MAX_SENDER_BYTES, MAX_TITLE_BYTES, MAX_TRACKED_SENDERS,
    SenderQuotaConfig,
};
