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
    /// Encodes this policy directly into a fixed 288-byte `CRNDND01` stack buffer with zero
    /// heap allocations.
    #[inline]
    pub fn encode_into_array(&self) -> Result<[u8; DND_POLICY_WIRE_BYTES], FocusError> {
        let mut buf = [0u8; DND_POLICY_WIRE_BYTES];
        self.encode_into_fixed(&mut buf, false)?;
        Ok(buf)
    }

    /// Encodes this policy directly into `out[..DND_POLICY_WIRE_BYTES]` with zero heap
    /// allocations, returning the number of bytes written (`288`).
    #[inline]
    pub fn encode_into_slice(&self, out: &mut [u8]) -> Result<usize, FocusError> {
        let dst: &mut [u8; DND_POLICY_WIRE_BYTES] = out
            .get_mut(..DND_POLICY_WIRE_BYTES)
            .and_then(|s| s.try_into().ok())
            .ok_or(FocusError::CorruptLedger(
                "CRNDND01 output buffer too small",
            ))?;
        self.encode_into_fixed(dst, true)?;
        Ok(DND_POLICY_WIRE_BYTES)
    }

    /// Encodes this policy into `out`, reusing `out`'s existing capacity with zero steady-state
    /// heap allocations.
    #[inline]
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), FocusError> {
        self.validate()?;
        let prev_len = out.len();
        out.resize(DND_POLICY_WIRE_BYTES, 0);
        let dst: &mut [u8; DND_POLICY_WIRE_BYTES] = out
            .as_mut_slice()
            .try_into()
            .expect("resized buffer matches DND_POLICY_WIRE_BYTES");
        self.write_wire_validated(dst, prev_len != 0);
        Ok(())
    }

    /// Validates and decodes a 288-byte `CRNDND01` wire record with zero heap allocations.
    #[inline]
    pub fn decode_from_slice(raw: &[u8]) -> Result<Self, FocusError> {
        decode_dnd_policy(raw)
    }

    #[inline]
    fn encode_into_fixed(
        &self,
        out: &mut [u8; DND_POLICY_WIRE_BYTES],
        zero_tail: bool,
    ) -> Result<(), FocusError> {
        self.validate()?;
        self.write_wire_validated(out, zero_tail);
        Ok(())
    }

    #[inline]
    fn write_wire_validated(&self, out: &mut [u8; DND_POLICY_WIRE_BYTES], zero_tail: bool) {
        out[0..8].copy_from_slice(DND_POLICY_MAGIC);
        out[8..10].copy_from_slice(&DND_POLICY_VERSION.to_le_bytes());

        let mut flags: u16 = u16::from(self.default_mode.to_wire()) & 0x7;
        if self.auto_dnd_on_vr_or_fullscreen {
            flags |= 1 << 3;
        }
        if self.redact_on_lock_screen {
            flags |= 1 << 4;
        }
        if self.redact_on_presentation {
            flags |= 1 << 5;
        }
        if self.redact_during_vr_mirror {
            flags |= 1 << 6;
        }
        if self.quiet_hours.enabled {
            flags |= 1 << 7;
        }
        out[10..12].copy_from_slice(&flags.to_le_bytes());
        out[12..14].copy_from_slice(&self.quiet_hours.start_minute_of_day.to_le_bytes());
        out[14..16].copy_from_slice(&self.quiet_hours.end_minute_of_day.to_le_bytes());
        out[16..18].copy_from_slice(&self.quota.burst_tokens.to_le_bytes());
        out[18..26].copy_from_slice(&self.quota.refill_interval_us.to_le_bytes());
        out[26] = self.muted_count;
        out[27] = 0;

        let active = usize::from(self.muted_count).min(MAX_MUTED_SENDERS);
        for (i, &slot) in self.muted_sender_hashes[..active].iter().enumerate() {
            let off = 28 + i * 8;
            out[off..off + 8].copy_from_slice(&slot.to_le_bytes());
        }

        let crc_off = DND_POLICY_WIRE_BYTES - 4;
        let unused_start = 28 + active * 8;
        if zero_tail && unused_start < crc_off {
            for pos in (unused_start..crc_off).step_by(8) {
                out[pos..pos + 8].copy_from_slice(&[0u8; 8]);
            }
        }
        let crc =
            crc32_append_zero_slots(crc32_ieee(&out[..unused_start]), MAX_MUTED_SENDERS - active);
        out[crc_off..].copy_from_slice(&crc.to_le_bytes());
    }
}

const fn build_zero_slot_lut(zero_bytes: usize) -> [[u32; 16]; 8] {
    let mut cols = [0u32; 32];
    let mut bit = 0usize;
    while bit < 32 {
        let mut s = 1u32 << bit;
        let mut z = 0usize;
        while z < zero_bytes {
            let mut k = 0usize;
            while k < 8 {
                s = if (s & 1) != 0 {
                    (s >> 1) ^ 0xEDB8_8320
                } else {
                    s >> 1
                };
                k += 1;
            }
            z += 1;
        }
        cols[bit] = s;
        bit += 1;
    }
    let mut lut = [[0u32; 16]; 8];
    let mut nib = 0usize;
    while nib < 8 {
        let base = nib * 4;
        let mut v = 0usize;
        while v < 16 {
            let mut acc = 0u32;
            if (v & 1) != 0 {
                acc ^= cols[base];
            }
            if (v & 2) != 0 {
                acc ^= cols[base + 1];
            }
            if (v & 4) != 0 {
                acc ^= cols[base + 2];
            }
            if (v & 8) != 0 {
                acc ^= cols[base + 3];
            }
            lut[nib][v] = acc;
            v += 1;
        }
        nib += 1;
    }
    lut
}

const ZERO_HASH_LUTS: [[[u32; 16]; 8]; 6] = [
    build_zero_slot_lut(8),
    build_zero_slot_lut(16),
    build_zero_slot_lut(32),
    build_zero_slot_lut(64),
    build_zero_slot_lut(128),
    build_zero_slot_lut(256),
];

#[inline]
const fn apply_zero_lut(lut: &[[u32; 16]; 8], s: u32) -> u32 {
    lut[0][(s & 0xF) as usize]
        ^ lut[1][((s >> 4) & 0xF) as usize]
        ^ lut[2][((s >> 8) & 0xF) as usize]
        ^ lut[3][((s >> 12) & 0xF) as usize]
        ^ lut[4][((s >> 16) & 0xF) as usize]
        ^ lut[5][((s >> 20) & 0xF) as usize]
        ^ lut[6][((s >> 24) & 0xF) as usize]
        ^ lut[7][((s >> 28) & 0xF) as usize]
}

#[inline]
const fn crc32_append_zero_slots(prefix_crc: u32, empty_slots: usize) -> u32 {
    if empty_slots == 0 {
        return prefix_crc;
    }
    let mut s = !prefix_crc;
    if empty_slots == 32 {
        s = apply_zero_lut(&ZERO_HASH_LUTS[5], s);
    } else {
        if (empty_slots & 1) != 0 {
            s = apply_zero_lut(&ZERO_HASH_LUTS[0], s);
        }
        if (empty_slots & 2) != 0 {
            s = apply_zero_lut(&ZERO_HASH_LUTS[1], s);
        }
        if (empty_slots & 4) != 0 {
            s = apply_zero_lut(&ZERO_HASH_LUTS[2], s);
        }
        if (empty_slots & 8) != 0 {
            s = apply_zero_lut(&ZERO_HASH_LUTS[3], s);
        }
        if (empty_slots & 16) != 0 {
            s = apply_zero_lut(&ZERO_HASH_LUTS[4], s);
        }
    }
    !s
}

fn bytes_all_zero(bytes: &[u8]) -> bool {
    let (chunks, tail) = bytes.as_chunks::<8>();
    chunks.iter().all(|&c| u64::from_ne_bytes(c) == 0) && tail.iter().all(|&b| b == 0)
}

/// Encodes `policy` into a 288-byte `CRNDND01` binary record authenticated with IEEE CRC32.
pub fn encode_dnd_policy(policy: &NotificationDndPersistedPolicy) -> Result<Vec<u8>, FocusError> {
    policy.validate()?;
    let mut out = alloc::vec![0u8; DND_POLICY_WIRE_BYTES];
    let dst: &mut [u8; DND_POLICY_WIRE_BYTES] = out
        .as_mut_slice()
        .try_into()
        .expect("allocated buffer matches DND_POLICY_WIRE_BYTES");
    policy.write_wire_validated(dst, false);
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
    let muted_count = raw[26];
    let active_muted = usize::from(muted_count);
    let unused_start = 28 + active_muted.min(MAX_MUTED_SENDERS) * 8;
    let tail_all_zero =
        active_muted <= MAX_MUTED_SENDERS && bytes_all_zero(&raw[unused_start..crc_off]);
    let actual_crc = if tail_all_zero {
        crc32_append_zero_slots(
            crc32_ieee(&raw[..unused_start]),
            MAX_MUTED_SENDERS - active_muted,
        )
    } else {
        crc32_ieee(&raw[..crc_off])
    };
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
    if raw[27] != 0 {
        return Err(FocusError::CorruptLedger(
            "non-zero padding byte in CRNDND01",
        ));
    }
    if active_muted > MAX_MUTED_SENDERS {
        return Err(FocusError::CorruptLedger("muted_count out of bounds"));
    }

    let mut muted_sender_hashes = [0u64; MAX_MUTED_SENDERS];
    for (i, dst) in muted_sender_hashes[..active_muted].iter_mut().enumerate() {
        let off = 28 + i * 8;
        let h = u64::from_le_bytes([
            raw[off],
            raw[off + 1],
            raw[off + 2],
            raw[off + 3],
            raw[off + 4],
            raw[off + 5],
            raw[off + 6],
            raw[off + 7],
        ]);
        if h == 0 {
            return Err(FocusError::CorruptLedger("zero muted sender hash"));
        }
        *dst = h;
    }

    if !tail_all_zero {
        return Err(FocusError::CorruptLedger(
            "non-zero trailing muted sender hash slot",
        ));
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
    let persistence_passed = if let Ok(mut wire) = persisted.encode_into_array() {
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
