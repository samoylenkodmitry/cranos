use alloc::string::String;
use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;
use crate::openai_sse::push_u64_dec;

use super::adaptive::{AdaptiveStreamController, ReprojectionMode, StreamFrameMetrics};
use super::calibration::{
    DEFAULT_SEATED_EYE_MM, DEFAULT_STANDING_EYE_MM, MAX_FLOOR_OFFSET_MM, MIN_FLOOR_OFFSET_MM,
    PlayspaceMode, VrPlayspaceCalibration,
};
use super::transport::{TransportArbiter, TransportHealth, TransportSwitchReason, VrTransportKind};
use super::tuner::{PolicyError, VrCodec, VrLinkProbe, VrRecommendedProfile, recommend_settings};

/// Binary magic bytes identifying a persisted VR stream & calibration ledger (`CRNVRS01`).
pub const POLICY_MAGIC: &[u8; 8] = b"CRNVRS01";
/// Binary schema version inside `CRNVRS01`.
pub const POLICY_VERSION: u16 = 1;
/// Exact serialized byte length of a [`VrPersistedPolicy`] record.
pub const POLICY_WIRE_BYTES: usize = 36;

/// Persistent CranVR stream preferences, transport override, and floor/eye calibration record.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrPersistedPolicy {
    /// Optional explicit user-pinned transport (`None` enables automatic USB/Wi-Fi failover).
    pub user_preferred_transport: Option<VrTransportKind>,
    /// Active or recommended stream profile.
    pub profile: VrRecommendedProfile,
    /// Calibrated posture mode.
    pub playspace_mode: PlayspaceMode,
    /// Calibrated eye height in millimeters (`700..=2_300`).
    pub eye_height_mm: u16,
    /// Calibrated room floor Y offset in millimeters.
    pub floor_y_mm: i32,
    /// Preserved standing fallback eye height in millimeters.
    pub last_valid_standing_mm: u16,
    /// Preserved seated fallback eye height in millimeters.
    pub last_valid_seated_mm: u16,
}

impl Default for VrPersistedPolicy {
    fn default() -> Self {
        Self {
            user_preferred_transport: None,
            profile: VrRecommendedProfile::default(),
            playspace_mode: PlayspaceMode::Standing,
            eye_height_mm: DEFAULT_STANDING_EYE_MM,
            floor_y_mm: 0,
            last_valid_standing_mm: DEFAULT_STANDING_EYE_MM,
            last_valid_seated_mm: DEFAULT_SEATED_EYE_MM,
        }
    }
}

impl VrPersistedPolicy {
    /// Validates every field including profile limits, posture bounds, and floor offsets.
    pub fn validate(&self) -> Result<(), PolicyError> {
        self.profile.validate()?;
        if !(MIN_FLOOR_OFFSET_MM..=MAX_FLOOR_OFFSET_MM).contains(&self.floor_y_mm) {
            return Err(PolicyError::CorruptLedger(
                "persisted floor_y_mm out of bounds",
            ));
        }
        if !self.playspace_mode.is_valid_eye_mm(self.eye_height_mm) {
            return Err(PolicyError::CorruptLedger(
                "persisted eye_height_mm out of bounds for playspace mode",
            ));
        }
        if !PlayspaceMode::Standing.is_valid_eye_mm(self.last_valid_standing_mm)
            || !PlayspaceMode::Seated.is_valid_eye_mm(self.last_valid_seated_mm)
        {
            return Err(PolicyError::CorruptLedger(
                "persisted fallback eye heights invalid",
            ));
        }
        Ok(())
    }

    /// Encodes `self` into a stack-allocated 36-byte `CRNVRS01` record authenticated with IEEE
    /// CRC32 with zero heap allocations.
    pub fn encode_array(&self) -> Result<[u8; POLICY_WIRE_BYTES], PolicyError> {
        self.validate()?;
        let mut out = [0u8; POLICY_WIRE_BYTES];
        out[0..8].copy_from_slice(POLICY_MAGIC);
        out[8..10].copy_from_slice(&POLICY_VERSION.to_le_bytes());

        let pref_code = match self.user_preferred_transport {
            None => 0u16,
            Some(t) => u16::from(t.to_wire()) + 1,
        };
        let sliced_bit = u16::from(self.profile.sliced_encoding);
        let flags: u16 = (pref_code & 0x3)
            | (u16::from(self.profile.codec.to_wire()) << 2)
            | (sliced_bit << 4)
            | (u16::from(self.playspace_mode.to_wire()) << 5);
        out[10..12].copy_from_slice(&flags.to_le_bytes());
        out[12..16].copy_from_slice(&self.profile.refresh_hz.to_le_bytes());
        out[16] = self.profile.resolution_scale_pct;
        out[17] = self.profile.safety_margin_pct;
        out[18..22].copy_from_slice(&self.profile.target_bitrate_kbps.to_le_bytes());
        out[22..24].copy_from_slice(&self.eye_height_mm.to_le_bytes());
        out[24..28].copy_from_slice(&self.floor_y_mm.to_le_bytes());
        out[28..30].copy_from_slice(&self.last_valid_standing_mm.to_le_bytes());
        out[30..32].copy_from_slice(&self.last_valid_seated_mm.to_le_bytes());

        let crc = crc32_ieee(&out[..32]);
        out[32..36].copy_from_slice(&crc.to_le_bytes());
        Ok(out)
    }

    /// Encodes `self` into caller-owned `out` with zero heap allocations once `out` has capacity
    /// for [`POLICY_WIRE_BYTES`].
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), PolicyError> {
        let bytes = self.encode_array()?;
        out.clear();
        out.extend_from_slice(&bytes);
        Ok(())
    }
}

/// Encodes `policy` into a 36-byte `CRNVRS01` binary record authenticated with IEEE CRC32.
pub fn encode_policy(policy: &VrPersistedPolicy) -> Result<Vec<u8>, PolicyError> {
    Ok(policy.encode_array()?.to_vec())
}

/// Strictly decodes and verifies a `CRNVRS01` binary ledger record.
pub fn decode_policy(raw: &[u8]) -> Result<VrPersistedPolicy, PolicyError> {
    if raw.len() != POLICY_WIRE_BYTES {
        return Err(PolicyError::CorruptLedger("bad CRNVRS01 record length"));
    }
    if &raw[0..8] != POLICY_MAGIC {
        return Err(PolicyError::CorruptLedger("bad CRNVRS01 magic"));
    }
    let version = u16::from_le_bytes([raw[8], raw[9]]);
    if version != POLICY_VERSION {
        return Err(PolicyError::CorruptLedger("unsupported CRNVRS01 version"));
    }
    let expected_crc = u32::from_le_bytes([raw[32], raw[33], raw[34], raw[35]]);
    let actual_crc = crc32_ieee(&raw[..32]);
    if actual_crc != expected_crc {
        return Err(PolicyError::CorruptLedger(
            "CRNVRS01 CRC32 checksum mismatch",
        ));
    }

    let flags = u16::from_le_bytes([raw[10], raw[11]]);
    if (flags >> 6) != 0 {
        return Err(PolicyError::CorruptLedger(
            "non-zero reserved flags in CRNVRS01",
        ));
    }
    let pref_code = (flags & 0x3) as u8;
    let user_preferred_transport = match pref_code {
        0 => None,
        v => Some(
            VrTransportKind::from_wire(v - 1)
                .ok_or(PolicyError::CorruptLedger("invalid transport preference"))?,
        ),
    };
    let codec = VrCodec::from_wire(((flags >> 2) & 0x3) as u8)
        .ok_or(PolicyError::CorruptLedger("invalid codec wire tag"))?;
    let sliced_encoding = ((flags >> 4) & 0x1) != 0;
    let playspace_mode = PlayspaceMode::from_wire(((flags >> 5) & 0x1) as u8)
        .ok_or(PolicyError::CorruptLedger("invalid playspace mode tag"))?;

    let refresh_hz = u32::from_le_bytes([raw[12], raw[13], raw[14], raw[15]]);
    let resolution_scale_pct = raw[16];
    let safety_margin_pct = raw[17];
    let target_bitrate_kbps = u32::from_le_bytes([raw[18], raw[19], raw[20], raw[21]]);
    let eye_height_mm = u16::from_le_bytes([raw[22], raw[23]]);
    let floor_y_mm = i32::from_le_bytes([raw[24], raw[25], raw[26], raw[27]]);
    let last_valid_standing_mm = u16::from_le_bytes([raw[28], raw[29]]);
    let last_valid_seated_mm = u16::from_le_bytes([raw[30], raw[31]]);

    let policy = VrPersistedPolicy {
        user_preferred_transport,
        profile: VrRecommendedProfile {
            refresh_hz,
            resolution_scale_pct,
            codec,
            target_bitrate_kbps,
            sliced_encoding,
            safety_margin_pct,
        },
        playspace_mode,
        eye_height_mm,
        floor_y_mm,
        last_valid_standing_mm,
        last_valid_seated_mm,
    };
    policy.validate()?;
    Ok(policy)
}

/// Decodes a `CRNVRS01` buffer or falls back cleanly to [`VrPersistedPolicy::default`].
/// Returns `(policy, loaded_cleanly)`.
pub fn decode_policy_or_default(raw: &[u8]) -> (VrPersistedPolicy, bool) {
    match decode_policy(raw) {
        Ok(policy) => (policy, true),
        Err(_) => (VrPersistedPolicy::default(), false),
    }
}

/// Deterministic self-test summary exposed over `/vr/stream/selftest`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct VrStreamPolicySelftestReport {
    /// Overall pass verdict across all subsystems.
    pub passed: bool,
    /// Verified mid-session USB -> Wi-Fi failover transition.
    pub failover_passed: bool,
    /// USB probe selected 120 Hz while degraded Wi-Fi stepped down cleanly.
    pub auto_tuner_passed: bool,
    /// Adaptive bitrate congestion backoff + recovery + ASW toggle + MTP <= 35 ms.
    pub adaptive_120hz_passed: bool,
    /// Floor-collapsed eye height was intercepted cleanly without dropping head to floor.
    pub calibration_guard_passed: bool,
    /// `CRNVRS01` encode/decode round-trip and bit-flip tamper rejection passed.
    pub persistence_passed: bool,
    /// Computed p99 Motion-to-Photon latency observed at 120 Hz, in microseconds.
    pub p99_mtp_us: u64,
}

impl VrStreamPolicySelftestReport {
    /// Writes a compact JSON representation of this selftest report into `out` with zero heap
    /// allocations once `out` has capacity.
    pub fn write_json_into(&self, out: &mut String) {
        let push_bool = |buf: &mut String, v: bool| buf.push_str(if v { "true" } else { "false" });
        out.clear();
        out.push_str("{\"passed\":");
        push_bool(out, self.passed);
        out.push_str(",\"failover_passed\":");
        push_bool(out, self.failover_passed);
        out.push_str(",\"auto_tuner_passed\":");
        push_bool(out, self.auto_tuner_passed);
        out.push_str(",\"adaptive_120hz_passed\":");
        push_bool(out, self.adaptive_120hz_passed);
        out.push_str(",\"calibration_guard_passed\":");
        push_bool(out, self.calibration_guard_passed);
        out.push_str(",\"persistence_passed\":");
        push_bool(out, self.persistence_passed);
        out.push_str(",\"p99_mtp_us\":");
        push_u64_dec(out, self.p99_mtp_us);
        out.push('}');
    }
}

/// Executes a deterministic end-to-end verification of `vr_stream_policy`.
pub fn run_selftest() -> VrStreamPolicySelftestReport {
    // 1. Mid-session USB -> Wi-Fi failover.
    let mut arbiter = TransportArbiter::default();
    arbiter.update_health(TransportHealth {
        kind: VrTransportKind::UsbTunnel,
        connected: true,
        rtt_us: 1_400,
        jitter_us: 180,
        loss_ppm: 0,
        throughput_kbps: 240_000,
        last_heartbeat_us: 1_000_000,
    });
    arbiter.update_health(TransportHealth {
        kind: VrTransportKind::WifiLan,
        connected: true,
        rtt_us: 5_200,
        jitter_us: 800,
        loss_ppm: 500,
        throughput_kbps: 145_000,
        last_heartbeat_us: 1_000_000,
    });
    let d0 = arbiter.evaluate(1_000_000);
    arbiter.update_health(TransportHealth {
        kind: VrTransportKind::UsbTunnel,
        connected: false,
        rtt_us: 0,
        jitter_us: 0,
        loss_ppm: 0,
        throughput_kbps: 0,
        last_heartbeat_us: 1_000_000,
    });
    let d1 = arbiter.evaluate(1_010_000);
    let failover_passed = d0.selected == Some(VrTransportKind::UsbTunnel)
        && d1.selected == Some(VrTransportKind::WifiLan)
        && d1.switched
        && d1.reason == Some(TransportSwitchReason::PrimaryLost);

    // 2. Auto-tuner 120 Hz on USB vs graceful fallback on congested Wi-Fi.
    let usb_prof = recommend_settings(&VrLinkProbe {
        transport: VrTransportKind::UsbTunnel,
        encode_us: 2_300,
        decode_us: 4_100,
        throughput_kbps: 240_000,
        rtt_us: 1_500,
        loss_ppm: 0,
        supports_hevc: true,
        supports_av1: true,
    });
    let wifi_congested = recommend_settings(&VrLinkProbe {
        transport: VrTransportKind::WifiLan,
        encode_us: 5_200,
        decode_us: 5_000,
        throughput_kbps: 42_000,
        rtt_us: 24_000,
        loss_ppm: 18_000,
        supports_hevc: true,
        supports_av1: false,
    });
    let auto_tuner_passed = matches!(usb_prof, Ok(p) if p.refresh_hz == 120)
        && matches!(wifi_congested, Ok(p) if p.refresh_hz == 72);

    // 3. Adaptive 120 Hz bitrate backoff + ASW toggle + MTP <= 35 ms.
    let mut ctrl = AdaptiveStreamController::new(120, 30_000, 140_000);
    for idx in 0..8u64 {
        ctrl.observe_frame(StreamFrameMetrics {
            timestamp_us: idx * 8_333,
            render_us: 6_200,
            encode_us: 3_600,
            transport_us: 4_500,
            decode_us: 4_800,
            display_wait_us: 2_000,
            queue_depth: 4,
            packet_loss_ppm: 28_000,
            frame_dropped: false,
        });
    }
    let dropped_kbps = ctrl.current_bitrate_kbps();
    let asw_engaged = ctrl.reprojection_mode() == ReprojectionMode::HalfRateAsw;
    for idx in 8..40u64 {
        ctrl.observe_frame(StreamFrameMetrics {
            timestamp_us: idx * 8_333,
            render_us: 3_400,
            encode_us: 2_200,
            transport_us: 2_100,
            decode_us: 4_200,
            display_wait_us: 1_500,
            queue_depth: 0,
            packet_loss_ppm: 0,
            frame_dropped: false,
        });
    }
    let snap = ctrl.snapshot();
    let adaptive_120hz_passed = dropped_kbps < 140_000
        && snap.bitrate_kbps > dropped_kbps
        && asw_engaged
        && snap.reprojection == ReprojectionMode::Off
        && snap.mtp_budget_passed;

    // 4. Floor calibration guard.
    let mut cal = VrPlayspaceCalibration::default();
    let bad = cal.apply_head_floor_reading(PlayspaceMode::Standing, 0, 0);
    let calibration_guard_passed =
        bad.guard_triggered && bad.effective_eye_height_mm == DEFAULT_STANDING_EYE_MM;

    // 5. CRNVRS01 roundtrip + tamper fallback (zero heap allocation via stack array).
    let persisted = VrPersistedPolicy::default();
    let persistence_passed = if let Ok(mut buf) = persisted.encode_array() {
        let ok_dec = decode_policy(&buf).ok() == Some(persisted);
        buf[20] ^= 0x10;
        let (fallback, loaded) = decode_policy_or_default(&buf);
        ok_dec && !loaded && fallback == VrPersistedPolicy::default()
    } else {
        false
    };

    let passed = failover_passed
        && auto_tuner_passed
        && adaptive_120hz_passed
        && calibration_guard_passed
        && persistence_passed;

    VrStreamPolicySelftestReport {
        passed,
        failover_passed,
        auto_tuner_passed,
        adaptive_120hz_passed,
        calibration_guard_passed,
        persistence_passed,
        p99_mtp_us: snap.p99_mtp_us,
    }
}
