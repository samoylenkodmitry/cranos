use crate::shader_handles::fnv1a64;

use super::focus::{
    AlertUrgency, DeliveryDecision, DesktopContext, FocusError, FocusMode, IncomingNotification,
    NotificationDecision,
};
use super::privacy::PrivacyIndicatorTracker;
use super::quota_inbox::{
    InboxEntry, InboxQueue, InboxSummary, MAX_MUTED_SENDERS, SenderQuotaConfig,
};

/// Unified Focus/DND policy engine combining context routing, container anti-spam rate limiting,
/// collapse-key inbox coalescing, and unforgeable privacy indicator state (zero hot-path allocs).
#[derive(Clone, Debug)]
pub struct NotificationDndEngine {
    context: DesktopContext,
    buckets: super::quota_inbox::SenderBucketTable,
    inbox: InboxQueue,
    privacy: PrivacyIndicatorTracker,
    muted_senders: [u64; MAX_MUTED_SENDERS],
    muted_count: usize,
    muted_bloom: u64,
    total_evaluated: u64,
    shown_banners: u64,
    redacted_banners: u64,
    queued_silently: u64,
    dropped_rate_limited: u64,
    suppressed_muted: u64,
    spoof_attempts_blocked: u64,
    critical_hardware_delivered: u64,
}

impl Default for NotificationDndEngine {
    fn default() -> Self {
        Self::new(DesktopContext::default(), SenderQuotaConfig::default())
            .expect("default notification/DND policy configuration must be valid")
    }
}

impl NotificationDndEngine {
    /// Creates an engine initialized with `context` and anti-spam `quota`.
    pub fn new(context: DesktopContext, quota: SenderQuotaConfig) -> Result<Self, FocusError> {
        context.quiet_hours.validate()?;
        quota.validate()?;
        Ok(Self {
            context,
            buckets: super::quota_inbox::SenderBucketTable::new(quota),
            inbox: InboxQueue::new(),
            privacy: PrivacyIndicatorTracker::new(),
            muted_senders: [0; MAX_MUTED_SENDERS],
            muted_count: 0,
            muted_bloom: 0,
            total_evaluated: 0,
            shown_banners: 0,
            redacted_banners: 0,
            queued_silently: 0,
            dropped_rate_limited: 0,
            suppressed_muted: 0,
            spoof_attempts_blocked: 0,
            critical_hardware_delivered: 0,
        })
    }

    /// Mutable access to compositor/VR/lock-screen context.
    pub fn context_mut(&mut self) -> &mut DesktopContext {
        &mut self.context
    }

    /// Current compositor/VR/lock-screen context.
    pub const fn context(&self) -> DesktopContext {
        self.context
    }

    /// Active anti-spam token-bucket configuration.
    pub const fn quota_config(&self) -> SenderQuotaConfig {
        self.buckets.config()
    }

    /// Updates anti-spam token-bucket configuration cleanly.
    pub fn set_quota_config(&mut self, quota: SenderQuotaConfig) -> Result<(), FocusError> {
        self.buckets.set_config(quota)
    }

    /// Mutable access to the unforgeable privacy indicator tracker.
    pub fn privacy_mut(&mut self) -> &mut PrivacyIndicatorTracker {
        &mut self.privacy
    }

    /// Read-only access to the unforgeable privacy indicator tracker.
    pub const fn privacy(&self) -> &PrivacyIndicatorTracker {
        &self.privacy
    }

    /// Current effective [`FocusMode`] incorporating fullscreen/VR, live screen capture, and
    /// quiet hours.
    pub fn effective_mode(&self) -> FocusMode {
        let priv_snap = self.privacy.snapshot();
        self.context.effective_mode(priv_snap.any_screen_exposure())
    }

    /// Mutes a logical sender (`sender_id` -> FNV-1a hash) with zero heap allocations.
    pub fn mute_sender(&mut self, sender_id: &str) -> Result<(), FocusError> {
        let h = fnv1a64(sender_id.as_bytes()).max(1);
        self.mute_sender_hash(h)
    }

    /// Mutes a pre-hashed sender identifier cleanly (idempotent).
    pub fn mute_sender_hash(&mut self, sender_hash: u64) -> Result<(), FocusError> {
        let h = sender_hash.max(1);
        let bit = 1u64 << (h & 63);
        if (self.muted_bloom & bit) != 0 && self.muted_senders[..self.muted_count].contains(&h) {
            return Ok(());
        }
        if self.muted_count >= MAX_MUTED_SENDERS {
            return Err(FocusError::MutedTableFull);
        }
        self.muted_senders[self.muted_count] = h;
        self.muted_count += 1;
        self.muted_bloom |= bit;
        Ok(())
    }

    /// Unmutes `sender_id`, returning `true` if it was present.
    pub fn unmute_sender(&mut self, sender_id: &str) -> bool {
        let h = fnv1a64(sender_id.as_bytes()).max(1);
        if (self.muted_bloom & (1u64 << (h & 63))) == 0 {
            return false;
        }
        if let Some(pos) = self.muted_senders[..self.muted_count]
            .iter()
            .position(|&x| x == h)
        {
            self.muted_count -= 1;
            self.muted_senders[pos] = self.muted_senders[self.muted_count];
            self.muted_senders[self.muted_count] = 0;
            let mut bloom = 0u64;
            for &m in &self.muted_senders[..self.muted_count] {
                bloom |= 1u64 << (m & 63);
            }
            self.muted_bloom = bloom;
            true
        } else {
            false
        }
    }

    /// Returns `true` if `sender_id` is currently muted.
    pub fn is_sender_muted(&self, sender_id: &str) -> bool {
        let h = fnv1a64(sender_id.as_bytes()).max(1);
        (self.muted_bloom & (1u64 << (h & 63))) != 0
            && self.muted_senders[..self.muted_count].contains(&h)
    }

    /// Active muted sender hashes.
    pub fn muted_sender_hashes(&self) -> &[u64] {
        &self.muted_senders[..self.muted_count]
    }

    /// Evaluates `msg` on the steady-state hot path with ZERO heap allocations.
    pub fn evaluate(&mut self, msg: &IncomingNotification<'_>) -> NotificationDecision {
        self.total_evaluated = self.total_evaluated.saturating_add(1);
        let priv_snap = self.privacy.snapshot();
        let effective_mode = self.context.effective_mode(priv_snap.any_screen_exposure());
        let sender_hash = fnv1a64(msg.sender_id.as_bytes()).max(1);

        // 1. Fail-closed CriticalHardware domain verification.
        if msg.urgency == AlertUrgency::CriticalHardware && !msg.origin.may_emit_critical_hardware()
        {
            self.spoof_attempts_blocked = self.spoof_attempts_blocked.saturating_add(1);
            return NotificationDecision {
                decision: DeliveryDecision::RejectedSpoofedCritical,
                effective_mode,
                effective_urgency: AlertUrgency::Normal,
                spoof_blocked: true,
                body_redacted: false,
                coalesced: false,
                sender_hash,
            };
        }

        let effective_urgency = msg.urgency;

        // 2. Host/Kernel CriticalHardware always cuts through mute, quotas, VR, and fullscreen DND.
        if effective_urgency == AlertUrgency::CriticalHardware {
            self.critical_hardware_delivered = self.critical_hardware_delivered.saturating_add(1);
            self.shown_banners = self.shown_banners.saturating_add(1);
            let coalesced = self
                .inbox
                .record(msg, sender_hash, effective_urgency, false);
            return NotificationDecision {
                decision: DeliveryDecision::ShowBanner,
                effective_mode,
                effective_urgency,
                spoof_blocked: false,
                body_redacted: false,
                coalesced,
                sender_hash,
            };
        }

        // 3. Explicit per-sender mute suppresses non-critical notifications immediately.
        if (self.muted_bloom & (1u64 << (sender_hash & 63))) != 0
            && self.muted_senders[..self.muted_count].contains(&sender_hash)
        {
            self.suppressed_muted = self.suppressed_muted.saturating_add(1);
            return NotificationDecision {
                decision: DeliveryDecision::SuppressedMutedSender,
                effective_mode,
                effective_urgency,
                spoof_blocked: false,
                body_redacted: false,
                coalesced: false,
                sender_hash,
            };
        }

        // 4. Per-sender anti-spam token bucket bounds container floods with zero allocs.
        if !self.buckets.try_consume(sender_hash, msg.timestamp_us) {
            self.dropped_rate_limited = self.dropped_rate_limited.saturating_add(1);
            return NotificationDecision {
                decision: DeliveryDecision::RateLimitedDropped,
                effective_mode,
                effective_urgency,
                spoof_blocked: false,
                body_redacted: false,
                coalesced: false,
                sender_hash,
            };
        }

        // 5. Mode-based interruption & privacy body redaction routing.
        let allow_popup = match effective_mode {
            FocusMode::Normal => effective_urgency >= AlertUrgency::Normal,
            FocusMode::WorkFocus => effective_urgency >= AlertUrgency::Important,
            FocusMode::PresentationScreenShare => effective_urgency >= AlertUrgency::Normal,
            FocusMode::GamingAndVr | FocusMode::SleepQuiet => false,
        };

        let should_redact = (self.context.lock_screen_active && self.context.redact_on_lock_screen)
            || ((effective_mode == FocusMode::PresentationScreenShare
                || priv_snap.screen_capture_active
                || priv_snap.remote_vnc_active)
                && self.context.redact_on_presentation)
            || (priv_snap.vr_mirror_active && self.context.redact_during_vr_mirror);

        let (decision, body_redacted) = if !allow_popup {
            self.queued_silently = self.queued_silently.saturating_add(1);
            (DeliveryDecision::QueueSilentlyInInbox, should_redact)
        } else if should_redact {
            self.redacted_banners = self.redacted_banners.saturating_add(1);
            (DeliveryDecision::ShowRedactedBanner, true)
        } else {
            self.shown_banners = self.shown_banners.saturating_add(1);
            (DeliveryDecision::ShowBanner, false)
        };

        let coalesced = self
            .inbox
            .record(msg, sender_hash, effective_urgency, body_redacted);

        NotificationDecision {
            decision,
            effective_mode,
            effective_urgency,
            spoof_blocked: false,
            body_redacted,
            coalesced,
            sender_hash,
        }
    }

    /// Looks up the latest coalesced inbox entry matching `(sender_id, collapse_key)`.
    pub fn inbox_entry_by_collapse(
        &self,
        sender_id: &str,
        collapse_key: &str,
    ) -> Option<&InboxEntry> {
        if collapse_key.is_empty() {
            return None;
        }
        let sender_hash = fnv1a64(sender_id.as_bytes()).max(1);
        self.inbox.find_by_collapse(sender_hash, collapse_key)
    }

    /// Summary of fixed-ring unread inbox queue.
    pub fn inbox_summary(&self) -> InboxSummary {
        self.inbox.summary()
    }

    /// Clears all entries currently retained in the unread inbox.
    pub fn clear_inbox(&mut self) {
        self.inbox.clear();
    }

    /// Total evaluated notifications since engine startup.
    pub const fn total_evaluated(&self) -> u64 {
        self.total_evaluated
    }

    /// Total full-body banners shown.
    pub const fn shown_banners(&self) -> u64 {
        self.shown_banners
    }

    /// Total privacy-redacted banners shown.
    pub const fn redacted_banners(&self) -> u64 {
        self.redacted_banners
    }

    /// Total notifications silently queued in the inbox without popup interruption.
    pub const fn queued_silently(&self) -> u64 {
        self.queued_silently
    }

    /// Total flood notifications dropped by per-sender token buckets.
    pub const fn dropped_rate_limited(&self) -> u64 {
        self.dropped_rate_limited
    }

    /// Total notifications suppressed by per-sender mutes.
    pub const fn suppressed_muted(&self) -> u64 {
        self.suppressed_muted
    }

    /// Total container/app `CriticalHardware` spoof attempts blocked fail-closed.
    pub const fn spoof_attempts_blocked(&self) -> u64 {
        self.spoof_attempts_blocked
    }

    /// Total genuine host/kernel `CriticalHardware` alerts delivered.
    pub const fn critical_hardware_delivered(&self) -> u64 {
        self.critical_hardware_delivered
    }
}
