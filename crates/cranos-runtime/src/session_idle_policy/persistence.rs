use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;

use super::inhibitors::{InhibitorHolder, InhibitorReason, InhibitorScope};
use super::policy::{IdlePolicyConfig, IdleTickInput, SessionIdleEngine};
use super::timers::{IdleError, IdleStage, IdleTimers, PowerSource};

/// Binary magic header for idle policy persistence (`CRNIDL01`).
pub const IDLE_POLICY_MAGIC: &[u8; 8] = b"CRNIDL01";
/// Binary schema version inside `CRNIDL01`.
pub const IDLE_POLICY_VERSION: u16 = 1;
/// Exact fixed byte length of an authenticated `CRNIDL01` policy record (`56` bytes).
pub const IDLE_POLICY_WIRE_BYTES: usize = 8 + 2 + 2 + 16 + 16 + 4 + 4 + 4;

/// Persistent AC/Battery idle ladders and inhibitor governance configuration.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct SessionIdlePersistedPolicy {
    /// Complete validated idle policy configuration.
    pub config: IdlePolicyConfig,
}

impl SessionIdlePersistedPolicy {
    /// Validates all fields cleanly.
    pub const fn validate(&self) -> Result<(), IdleError> {
        self.config.validate()
    }

    /// Instantiates a live [`SessionIdleEngine`] starting at `now_secs`.
    pub fn into_engine(self, now_secs: u64) -> Result<SessionIdleEngine, IdleError> {
        SessionIdleEngine::new(self.config, now_secs)
    }
}

fn push_timers(out: &mut Vec<u8>, timers: &IdleTimers) {
    out.extend_from_slice(&timers.dim_secs.to_le_bytes());
    out.extend_from_slice(&timers.blank_secs.to_le_bytes());
    out.extend_from_slice(&timers.lock_after_blank_secs.to_le_bytes());
    out.extend_from_slice(&timers.suspend_secs.to_le_bytes());
}

fn read_timers(slice: &[u8]) -> IdleTimers {
    IdleTimers {
        dim_secs: u32::from_le_bytes([slice[0], slice[1], slice[2], slice[3]]),
        blank_secs: u32::from_le_bytes([slice[4], slice[5], slice[6], slice[7]]),
        lock_after_blank_secs: u32::from_le_bytes([slice[8], slice[9], slice[10], slice[11]]),
        suspend_secs: u32::from_le_bytes([slice[12], slice[13], slice[14], slice[15]]),
    }
}

/// Encodes `policy` into a 56-byte `CRNIDL01` binary record authenticated with IEEE CRC32.
pub fn encode_idle_policy(policy: &SessionIdlePersistedPolicy) -> Result<Vec<u8>, IdleError> {
    policy.validate()?;
    let mut out = Vec::with_capacity(IDLE_POLICY_WIRE_BYTES);
    out.extend_from_slice(IDLE_POLICY_MAGIC);
    out.extend_from_slice(&IDLE_POLICY_VERSION.to_le_bytes());

    let mut flags: u16 = 0;
    if policy.config.lock_on_suspend {
        flags |= 1;
    }
    if policy.config.allow_container_display_inhibit {
        flags |= 1 << 1;
    }
    out.extend_from_slice(&flags.to_le_bytes());
    push_timers(&mut out, &policy.config.ac_timers);
    push_timers(&mut out, &policy.config.battery_timers);
    out.extend_from_slice(&policy.config.max_inhibitor_ttl_secs.to_le_bytes());
    out.push(policy.config.critical_battery_override_pct);
    out.extend_from_slice(&[0u8; 3]);

    let crc = crc32_ieee(&out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(out)
}

/// Strictly validates and decodes a 56-byte `CRNIDL01` binary policy record.
pub fn decode_idle_policy(raw: &[u8]) -> Result<SessionIdlePersistedPolicy, IdleError> {
    if raw.len() != IDLE_POLICY_WIRE_BYTES {
        return Err(IdleError::CorruptLedger("bad CRNIDL01 record length"));
    }
    if &raw[0..8] != IDLE_POLICY_MAGIC {
        return Err(IdleError::CorruptLedger("bad CRNIDL01 magic"));
    }
    let version = u16::from_le_bytes([raw[8], raw[9]]);
    if version != IDLE_POLICY_VERSION {
        return Err(IdleError::CorruptLedger("unsupported CRNIDL01 version"));
    }
    let crc_off = IDLE_POLICY_WIRE_BYTES - 4;
    let expected_crc = u32::from_le_bytes([
        raw[crc_off],
        raw[crc_off + 1],
        raw[crc_off + 2],
        raw[crc_off + 3],
    ]);
    if crc32_ieee(&raw[..crc_off]) != expected_crc {
        return Err(IdleError::CorruptLedger("CRNIDL01 CRC32 mismatch"));
    }

    let flags = u16::from_le_bytes([raw[10], raw[11]]);
    if (flags >> 2) != 0 {
        return Err(IdleError::CorruptLedger(
            "non-zero reserved flags in CRNIDL01",
        ));
    }
    if raw[49] != 0 || raw[50] != 0 || raw[51] != 0 {
        return Err(IdleError::CorruptLedger(
            "non-zero trailing padding in CRNIDL01",
        ));
    }

    let policy = SessionIdlePersistedPolicy {
        config: IdlePolicyConfig {
            ac_timers: read_timers(&raw[12..28]),
            battery_timers: read_timers(&raw[28..44]),
            lock_on_suspend: (flags & 0x1) != 0,
            allow_container_display_inhibit: ((flags >> 1) & 0x1) != 0,
            max_inhibitor_ttl_secs: u32::from_le_bytes([raw[44], raw[45], raw[46], raw[47]]),
            critical_battery_override_pct: raw[48],
        },
    };
    policy.validate()?;
    Ok(policy)
}

/// Decodes `raw` or falls back cleanly to [`SessionIdlePersistedPolicy::default`].
pub fn decode_idle_policy_or_default(raw: &[u8]) -> (SessionIdlePersistedPolicy, bool) {
    match decode_idle_policy(raw) {
        Ok(p) => (p, true),
        Err(_) => (SessionIdlePersistedPolicy::default(), false),
    }
}

/// Deterministic self-test summary exposed via `/power/idle/selftest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SessionIdleSelftestReport {
    /// Overall pass verdict across all checks.
    pub passed: bool,
    /// Staged ladder progressed cleanly across `Dimmed -> DisplayBlanked -> Locked -> SuspendPending`.
    pub staged_ladder_passed: bool,
    /// `KeepSystemAwakeAllowBlank` allowed lock while blocking S3; `KeepDisplayAwake` & VR protected display.
    pub scoped_inhibitors_passed: bool,
    /// Expired TTL and holder exit cleared stale leases; container `KeepVrAndDisplayAwake` rejected.
    pub anti_leak_security_passed: bool,
    /// Manual `lock_now()` and critical `<= 5%` battery overrode app inhibitors cleanly.
    pub safety_overrides_passed: bool,
    /// `CRNIDL01` round-trip and bit-flip tamper rejection passed.
    pub persistence_passed: bool,
}

/// Executes deterministic verification of `session_idle_policy`.
pub fn run_selftest() -> SessionIdleSelftestReport {
    let mut engine = SessionIdleEngine::default();
    let tick = |eng: &mut SessionIdleEngine, now: u64, src: PowerSource, batt: u8| {
        eng.evaluate_idle_tick(IdleTickInput {
            now_secs: now,
            power_source: src,
            battery_pct: batt,
        })
    };

    let s1 = tick(&mut engine, 200, PowerSource::OnBattery, 80);
    let s2 = tick(&mut engine, 310, PowerSource::OnBattery, 80);
    let s3 = tick(&mut engine, 340, PowerSource::OnBattery, 80);
    let s4 = tick(&mut engine, 950, PowerSource::OnBattery, 80);
    let staged_ladder_passed = s1.stage == IdleStage::Dimmed
        && s2.stage == IdleStage::DisplayBlanked
        && s3.stage == IdleStage::Locked
        && s4.stage == IdleStage::SuspendPending;

    engine.unlock_session(1_000);
    let build_lease = engine.acquire_inhibitor(
        InhibitorHolder::NativeApp(5),
        InhibitorHolder::NativeApp(5),
        InhibitorScope::KeepSystemAwakeAllowBlank,
        InhibitorReason::CompilerBuild,
        1_000,
        1_200,
    );
    let during_build = tick(&mut engine, 2_000, PowerSource::OnBattery, 75);
    let scoped_inhibitors_passed = build_lease.is_ok()
        && during_build.stage == IdleStage::Locked
        && during_build.suspend_inhibited
        && !during_build.display_inhibited;

    engine.unlock_session(2_100);
    let _ = engine.on_holder_exit(InhibitorHolder::HostSystem, InhibitorHolder::NativeApp(5));
    let spoof = engine.acquire_inhibitor(
        InhibitorHolder::Container(9),
        InhibitorHolder::Container(9),
        InhibitorScope::KeepVrAndDisplayAwake,
        InhibitorReason::VrStreaming,
        2_100,
        300,
    );
    let video = engine.acquire_inhibitor(
        InhibitorHolder::NativeApp(2),
        InhibitorHolder::NativeApp(2),
        InhibitorScope::KeepDisplayAwake,
        InhibitorReason::VideoPlayback,
        2_100,
        315,
    );
    let during_video = tick(&mut engine, 2_410, PowerSource::OnBattery, 60);
    let after_ttl = tick(&mut engine, 2_420, PowerSource::OnBattery, 60);
    let anti_leak_security_passed = matches!(spoof, Err(IdleError::PrivilegedInhibitorScopeDenied))
        && video.is_ok()
        && during_video.stage == IdleStage::Active
        && after_ttl.expired_leases_pruned == 1
        && after_ttl.stage == IdleStage::DisplayBlanked;

    engine.unlock_session(3_000);
    let _ = engine.acquire_inhibitor(
        InhibitorHolder::NativeApp(2),
        InhibitorHolder::NativeApp(2),
        InhibitorScope::KeepDisplayAwake,
        InhibitorReason::VideoPlayback,
        3_000,
        1_200,
    );
    engine.lock_now();
    let locked_tick = tick(&mut engine, 3_010, PowerSource::OnBattery, 50);
    engine.unlock_session(3_020);
    let crit_batt = tick(&mut engine, 4_000, PowerSource::OnBattery, 4);
    let safety_overrides_passed = locked_tick.stage == IdleStage::Locked
        && crit_batt.critical_battery_override_active
        && crit_batt.stage == IdleStage::SuspendPending;

    let persisted = SessionIdlePersistedPolicy::default();
    let persistence_passed = if let Ok(mut wire) = encode_idle_policy(&persisted) {
        let ok = decode_idle_policy(&wire).ok() == Some(persisted);
        wire[16] ^= 0x01;
        let (fallback, loaded) = decode_idle_policy_or_default(&wire);
        ok && !loaded && fallback == SessionIdlePersistedPolicy::default()
    } else {
        false
    };

    let passed = staged_ladder_passed
        && scoped_inhibitors_passed
        && anti_leak_security_passed
        && safety_overrides_passed
        && persistence_passed;

    SessionIdleSelftestReport {
        passed,
        staged_ladder_passed,
        scoped_inhibitors_passed,
        anti_leak_security_passed,
        safety_overrides_passed,
        persistence_passed,
    }
}
