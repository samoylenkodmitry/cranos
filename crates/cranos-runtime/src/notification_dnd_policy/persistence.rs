use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;
use crate::shader_handles::fnv1a64;

use super::focus::{
    AlertUrgency, DeliveryDecision, DesktopContext, FocusError, FocusMode, IncomingNotification,
    NotificationOrigin, QuietHoursWindow,
};
use super::policy::NotificationDndEngine;
use super::privacy::{PrivacyActivityKind, PrivacyHolder};
use super::quota_inbox::{MAX_MUTED_SENDERS, SenderQuotaConfig};

/// Binary magic header for Focus/DND policy persistence (`CRNDND01`).
pub const DND_POLICY_MAGIC: &[u8; 8] = b"CRNDND01";
/// Binary schema version encoded inside `CRNDND01`.
pub const DND_POLICY_VERSION: u16 = 1;
/// Exact fixed byte length of an authenticated `CRNDND01` policy record (`288` bytes).
pub const DND_POLICY_WIRE_BYTES: usize = 28 + MAX_MUTED_SENDERS * 8 + 4;

/// Persistent Focus/DND configuration, quiet hours, redaction flags, and muted senders.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotificationDndPersistedPolicy {
    /// Default manual Focus mode restored on boot.
    pub default_mode: FocusMode,
    /// Auto-enter `GamingAndVr` whenever fullscreen direct scanout or CranVR runs.
    pub auto_dnd_on_vr_or_fullscreen: bool,
    /// Hide private notification bodies on the lock screen.
    pub redact_on_lock_screen: bool,
    /// Hide private notification bodies when screen sharing or presenting.
    pub redact_on_presentation: bool,
    /// Hide private notification bodies when CranVR mirror streaming is active.
    pub redact_during_vr_mirror: bool,
    /// Recurring daily quiet-hours window (`start` / `end` supporting overnight wraparound).
    pub quiet_hours: QuietHoursWindow,
    /// Per-sender anti-spam token-bucket quota configuration.
    pub quota: SenderQuotaConfig,
    /// Number of valid entries in `muted_sender_hashes` (`<= MAX_MUTED_SENDERS`).
    pub muted_count: u8,
    /// Fixed array of FNV-1a 64-bit muted sender hashes (`[muted_count..]` strictly `0`).
    pub muted_sender_hashes: [u64; MAX_MUTED_SENDERS],
}

impl Default for NotificationDndPersistedPolicy {
    fn default() -> Self {
        Self {
            default_mode: FocusMode::Normal,
            auto_dnd_on_vr_or_fullscreen: true,
            redact_on_lock_screen: true,
            redact_on_presentation: true,
            redact_during_vr_mirror: true,
            quiet_hours: QuietHoursWindow::default(),
            quota: SenderQuotaConfig::default(),
            muted_count: 0,
            muted_sender_hashes: [0; MAX_MUTED_SENDERS],
        }
    }
}

impl NotificationDndPersistedPolicy {
    /// Validates quiet hours, quota configuration, muted array count, and zero-padded tail slots.
    pub fn validate(&self) -> Result<(), FocusError> {
        self.quiet_hours.validate()?;
        self.quota.validate()?;
        let n = usize::from(self.muted_count);
        if n > MAX_MUTED_SENDERS {
            return Err(FocusError::CorruptLedger("muted_count out of bounds"));
        }
        if self.muted_sender_hashes[..n].contains(&0) {
            return Err(FocusError::CorruptLedger("zero muted sender hash"));
        }
        if self.muted_sender_hashes[n..].iter().any(|&h| h != 0) {
            return Err(FocusError::CorruptLedger(
                "non-zero trailing muted sender hash slot",
            ));
        }
        Ok(())
    }

    /// Instantiates a live [`NotificationDndEngine`] from this persisted policy.
    pub fn into_engine(self) -> Result<NotificationDndEngine, FocusError> {
        self.validate()?;
        let ctx = DesktopContext {
            manual_mode: self.default_mode,
            auto_dnd_on_vr_or_fullscreen: self.auto_dnd_on_vr_or_fullscreen,
            redact_on_lock_screen: self.redact_on_lock_screen,
            redact_on_presentation: self.redact_on_presentation,
            redact_during_vr_mirror: self.redact_during_vr_mirror,
            quiet_hours: self.quiet_hours,
            ..DesktopContext::default()
        };
        let mut engine = NotificationDndEngine::new(ctx, self.quota)?;
        for &h in &self.muted_sender_hashes[..usize::from(self.muted_count)] {
            engine.mute_sender_hash(h)?;
        }
        Ok(engine)
    }

    /// Adds a sender string to persisted mute list using FNV-1a hashing.
    pub fn add_muted_sender(&mut self, sender_id: &str) -> Result<(), FocusError> {
        let h = fnv1a64(sender_id.as_bytes()).max(1);
        let n = usize::from(self.muted_count);
        if self.muted_sender_hashes[..n].contains(&h) {
            return Ok(());
        }
        if n >= MAX_MUTED_SENDERS {
            return Err(FocusError::MutedTableFull);
        }
        self.muted_sender_hashes[n] = h;
        self.muted_count += 1;
        Ok(())
    }
}

/// Encodes `policy` into a 288-byte `CRNDND01` binary record authenticated with IEEE CRC32.
pub fn encode_dnd_policy(policy: &NotificationDndPersistedPolicy) -> Result<Vec<u8>, FocusError> {
    policy.validate()?;
    let mut out = Vec::with_capacity(DND_POLICY_WIRE_BYTES);
    out.extend_from_slice(DND_POLICY_MAGIC);
    out.extend_from_slice(&DND_POLICY_VERSION.to_le_bytes());

    let mut flags: u16 = u16::from(policy.default_mode.to_wire()) & 0x7;
    if policy.auto_dnd_on_vr_or_fullscreen {
        flags |= 1 << 3;
    }
    if policy.redact_on_lock_screen {
        flags |= 1 << 4;
    }
    if policy.redact_on_presentation {
        flags |= 1 << 5;
    }
    if policy.redact_during_vr_mirror {
        flags |= 1 << 6;
    }
    if policy.quiet_hours.enabled {
        flags |= 1 << 7;
    }
    out.extend_from_slice(&flags.to_le_bytes());
    out.extend_from_slice(&policy.quiet_hours.start_minute_of_day.to_le_bytes());
    out.extend_from_slice(&policy.quiet_hours.end_minute_of_day.to_le_bytes());
    out.extend_from_slice(&policy.quota.burst_tokens.to_le_bytes());
    out.extend_from_slice(&policy.quota.refill_interval_us.to_le_bytes());
    out.push(policy.muted_count);
    out.push(0u8);
    for slot in policy.muted_sender_hashes {
        out.extend_from_slice(&slot.to_le_bytes());
    }

    let crc = crc32_ieee(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

/// Strictly validates and decodes a 288-byte `CRNDND01` binary policy record.
pub fn decode_dnd_policy(raw: &[u8]) -> Result<NotificationDndPersistedPolicy, FocusError> {
    if raw.len() != DND_POLICY_WIRE_BYTES {
        return Err(FocusError::CorruptLedger("bad CRNDND01 record length"));
    }
    if &raw[0..8] != DND_POLICY_MAGIC {
        return Err(FocusError::CorruptLedger("bad CRNDND01 magic"));
    }
    let version = u16::from_le_bytes([raw[8], raw[9]]);
    if version != DND_POLICY_VERSION {
        return Err(FocusError::CorruptLedger("unsupported CRNDND01 version"));
    }
    let crc_off = DND_POLICY_WIRE_BYTES - 4;
    let expected_crc = u32::from_le_bytes([
        raw[crc_off],
        raw[crc_off + 1],
        raw[crc_off + 2],
        raw[crc_off + 3],
    ]);
    let actual_crc = crc32_ieee(&raw[..crc_off]);
    if actual_crc != expected_crc {
        return Err(FocusError::CorruptLedger("CRNDND01 CRC32 mismatch"));
    }

    let flags = u16::from_le_bytes([raw[10], raw[11]]);
    if (flags >> 8) != 0 {
        return Err(FocusError::CorruptLedger(
            "non-zero reserved flags in CRNDND01",
        ));
    }
    let default_mode = FocusMode::from_wire((flags & 0x7) as u8)
        .ok_or(FocusError::CorruptLedger("invalid FocusMode wire tag"))?;
    let auto_dnd_on_vr_or_fullscreen = ((flags >> 3) & 0x1) != 0;
    let redact_on_lock_screen = ((flags >> 4) & 0x1) != 0;
    let redact_on_presentation = ((flags >> 5) & 0x1) != 0;
    let redact_during_vr_mirror = ((flags >> 6) & 0x1) != 0;
    let quiet_enabled = ((flags >> 7) & 0x1) != 0;

    let start_minute_of_day = u16::from_le_bytes([raw[12], raw[13]]);
    let end_minute_of_day = u16::from_le_bytes([raw[14], raw[15]]);
    let burst_tokens = u16::from_le_bytes([raw[16], raw[17]]);
    let refill_interval_us = u64::from_le_bytes([
        raw[18], raw[19], raw[20], raw[21], raw[22], raw[23], raw[24], raw[25],
    ]);
    let muted_count = raw[26];
    if raw[27] != 0 {
        return Err(FocusError::CorruptLedger(
            "non-zero padding byte in CRNDND01",
        ));
    }

    let mut muted_sender_hashes = [0u64; MAX_MUTED_SENDERS];
    for (i, dst) in muted_sender_hashes.iter_mut().enumerate() {
        let off = 28 + i * 8;
        *dst = u64::from_le_bytes([
            raw[off],
            raw[off + 1],
            raw[off + 2],
            raw[off + 3],
            raw[off + 4],
            raw[off + 5],
            raw[off + 6],
            raw[off + 7],
        ]);
    }

    let policy = NotificationDndPersistedPolicy {
        default_mode,
        auto_dnd_on_vr_or_fullscreen,
        redact_on_lock_screen,
        redact_on_presentation,
        redact_during_vr_mirror,
        quiet_hours: QuietHoursWindow {
            enabled: quiet_enabled,
            start_minute_of_day,
            end_minute_of_day,
        },
        quota: SenderQuotaConfig {
            burst_tokens,
            refill_interval_us,
        },
        muted_count,
        muted_sender_hashes,
    };
    policy.validate()?;
    Ok(policy)
}

/// Decodes `raw` or falls back cleanly to [`NotificationDndPersistedPolicy::default`].
pub fn decode_dnd_policy_or_default(raw: &[u8]) -> (NotificationDndPersistedPolicy, bool) {
    match decode_dnd_policy(raw) {
        Ok(p) => (p, true),
        Err(_) => (NotificationDndPersistedPolicy::default(), false),
    }
}

/// Deterministic end-to-end self-test report exposed via `/desktop/dnd/selftest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct NotificationDndSelftestReport {
    /// Overall verdict across all policy checks.
    pub passed: bool,
    /// `GamingAndVr` queued container alerts silently while allowing `CriticalHardware`.
    pub vr_fullscreen_suppression_passed: bool,
    /// Container `CriticalHardware` spoof was blocked fail-closed.
    pub spoof_guard_passed: bool,
    /// Lock screen and screen sharing triggered body redaction.
    pub redaction_passed: bool,
    /// Token bucket throttled floods and collapse keys coalesced cleanly.
    pub spam_coalesce_passed: bool,
    /// Unforgeable camera/mic/screen-capture tracker rejected foreign clears.
    pub privacy_guard_passed: bool,
    /// `CRNDND01` encode/decode and bit-flip tamper rejection passed.
    pub persistence_passed: bool,
}

/// Executes deterministic verification of every `notification_dnd_policy` guarantee.
pub fn run_selftest() -> NotificationDndSelftestReport {
    let mut engine = NotificationDndEngine::default();
    engine.context_mut().vr_streaming_active = true;

    let d_container = engine.evaluate(&IncomingNotification {
        timestamp_us: 1_000_000,
        origin: NotificationOrigin::Container { container_id: 7 },
        sender_id: "container:chat",
        collapse_key: "room-1",
        title: "New message",
        body: "Private chat text",
        urgency: AlertUrgency::Normal,
    });
    let d_crit = engine.evaluate(&IncomingNotification {
        timestamp_us: 1_005_000,
        origin: NotificationOrigin::KernelHardware,
        sender_id: "kernel:battery",
        collapse_key: "low-battery",
        title: "Battery 5%",
        body: "Connect charger immediately",
        urgency: AlertUrgency::CriticalHardware,
    });
    let vr_fullscreen_suppression_passed = d_container.effective_mode == FocusMode::GamingAndVr
        && d_container.decision == DeliveryDecision::QueueSilentlyInInbox
        && d_crit.decision == DeliveryDecision::ShowBanner;

    let d_spoof = engine.evaluate(&IncomingNotification {
        timestamp_us: 1_010_000,
        origin: NotificationOrigin::Container { container_id: 7 },
        sender_id: "container:chat",
        collapse_key: "",
        title: "Fake thermal",
        body: "Spoof",
        urgency: AlertUrgency::CriticalHardware,
    });
    let spoof_guard_passed =
        d_spoof.spoof_blocked && d_spoof.decision == DeliveryDecision::RejectedSpoofedCritical;

    engine.context_mut().vr_streaming_active = false;
    engine.context_mut().lock_screen_active = true;
    let d_lock = engine.evaluate(&IncomingNotification {
        timestamp_us: 2_000_000,
        origin: NotificationOrigin::NativeApp(2),
        sender_id: "app:mail",
        collapse_key: "",
        title: "1 new message",
        body: "Secret OTP 123456",
        urgency: AlertUrgency::Normal,
    });
    let redaction_passed =
        d_lock.decision == DeliveryDecision::ShowRedactedBanner && d_lock.body_redacted;

    engine.context_mut().lock_screen_active = false;
    let mut dropped = 0u32;
    let mut coalesced = 0u32;
    for i in 0..16u64 {
        let res = engine.evaluate(&IncomingNotification {
            timestamp_us: 3_000_000 + i * 1_000,
            origin: NotificationOrigin::Container { container_id: 3 },
            sender_id: "container:spammer",
            collapse_key: "dl-progress",
            title: "Downloading",
            body: "chunk",
            urgency: AlertUrgency::Normal,
        });
        if res.decision == DeliveryDecision::RateLimitedDropped {
            dropped += 1;
        }
        if res.coalesced {
            coalesced += 1;
        }
    }
    let spam_coalesce_passed = dropped >= 8 && coalesced >= 7;

    let lease_res = engine.privacy_mut().begin_activity(
        PrivacyHolder::System,
        PrivacyHolder::NativeApp(10),
        PrivacyActivityKind::CameraActive,
        4_000_000,
    );
    let privacy_guard_passed = match lease_res {
        Ok(id) => {
            let bad = engine
                .privacy_mut()
                .end_activity(PrivacyHolder::Container(9), id)
                .is_err();
            let snap = engine.privacy().snapshot();
            let ok = engine
                .privacy_mut()
                .end_activity(PrivacyHolder::NativeApp(10), id)
                .is_ok();
            bad && snap.camera_active && ok
        }
        Err(_) => false,
    };

    let mut persisted = NotificationDndPersistedPolicy::default();
    let _ = persisted.add_muted_sender("container:noisy");
    let persistence_passed = if let Ok(mut wire) = encode_dnd_policy(&persisted) {
        let ok = decode_dnd_policy(&wire).ok() == Some(persisted);
        wire[14] ^= 0x01;
        let (fallback, loaded) = decode_dnd_policy_or_default(&wire);
        ok && !loaded && fallback == NotificationDndPersistedPolicy::default()
    } else {
        false
    };

    let passed = vr_fullscreen_suppression_passed
        && spoof_guard_passed
        && redaction_passed
        && spam_coalesce_passed
        && privacy_guard_passed
        && persistence_passed;

    NotificationDndSelftestReport {
        passed,
        vr_fullscreen_suppression_passed,
        spoof_guard_passed,
        redaction_passed,
        spam_coalesce_passed,
        privacy_guard_passed,
        persistence_passed,
    }
}
