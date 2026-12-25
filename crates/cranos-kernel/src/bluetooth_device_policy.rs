//! Kernel status and self-test diagnostics wrapper for
//! [`cranos_runtime::bluetooth_device_policy`].

use alloc::format;
use alloc::string::String;

use cranos_runtime::bluetooth_device_policy::{
    AudioCoexInput, BT_POLICY_VERSION, BtAudioProfile, BtPolicyConfig, BtPolicySelftestReport,
    DEFAULT_DISCOVERABLE_TIMEOUT_SECS, MAX_DISCOVERABLE_TIMEOUT_SECS, evaluate_audio_and_coex,
    run_selftest, wifi_band_from_freq_mhz,
};
use serde_json::{Value, json};

use crate::sync::SpinMutex;
use crate::{audio, lock_screen, net, vr_host, wifi};

struct KernelBluetoothPolicyState {
    config_generation: u64,
    radio_enabled: bool,
    auto_reconnect: bool,
    auto_switch_hfp_on_call: bool,
    require_mitm_for_hid: bool,
    discoverable_timeout_secs: u16,
    last_selftest: Option<BtPolicySelftestReport>,
    queries: u64,
}

impl KernelBluetoothPolicyState {
    const fn new() -> Self {
        Self {
            config_generation: 1,
            radio_enabled: true,
            auto_reconnect: true,
            auto_switch_hfp_on_call: true,
            require_mitm_for_hid: true,
            discoverable_timeout_secs: DEFAULT_DISCOVERABLE_TIMEOUT_SECS,
            last_selftest: None,
            queries: 0,
        }
    }

    fn policy_summary(&self) -> BtPolicyConfig {
        BtPolicyConfig {
            generation: self.config_generation,
            radio_enabled: self.radio_enabled,
            auto_reconnect: self.auto_reconnect,
            auto_switch_hfp_on_call: self.auto_switch_hfp_on_call,
            require_mitm_for_hid: self.require_mitm_for_hid,
            discoverable_timeout_secs: self.discoverable_timeout_secs,
            bonded_devices: alloc::vec::Vec::new(),
        }
    }
}

static BLUETOOTH_POLICY_STATE: SpinMutex<KernelBluetoothPolicyState> =
    SpinMutex::new(KernelBluetoothPolicyState::new());

/// Evaluates read-only live lock-screen, airgap, Wi-Fi frequency band, audio, and VR telemetry
/// against [`cranos_runtime::bluetooth_device_policy`] (`GET /bluetooth/policy/status`).
pub fn status_json() -> String {
    let lock_screen_active = lock_screen::is_locked();
    let airgap_enabled = net::is_airgap();
    let vr_streaming_active = vr_host::is_busy();
    let audio_snap = audio::snapshot();
    let wifi_val: Option<Value> = serde_json::from_str(&wifi::status_json()).ok();
    let wifi_available = wifi_val
        .as_ref()
        .and_then(|v| v.get("available"))
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let wifi_freq_mhz = wifi_val
        .as_ref()
        .and_then(|v| v.get("freq_mhz"))
        .and_then(Value::as_u64)
        .unwrap_or(0);
    let wifi_band_ghz = if wifi_available {
        wifi_band_from_freq_mhz(wifi_freq_mhz)
    } else {
        0
    };

    let (queries, cfg, coex_decision, last_selftest) = {
        let mut st = BLUETOOTH_POLICY_STATE.lock();
        st.queries = st.queries.saturating_add(1);
        let cfg = st.policy_summary();
        let input = AudioCoexInput {
            airgap_enabled,
            radio_enabled: cfg.radio_enabled,
            headphones_connected: false,
            speaker_connected: false,
            gamepad_connected: false,
            active_voice_call: false,
            voice_call_needs_bt_mic: false,
            hardware_mic_muted: audio_snap.cfg.muted,
            wifi_band_ghz,
            vr_streaming_active,
        };
        let dec = evaluate_audio_and_coex(cfg.radio_enabled, cfg.auto_switch_hfp_on_call, &input);
        let selftest = st.last_selftest.as_ref().map(|r| {
            json!({
                "passed": r.passed,
                "discoverable_lock_airgap_verified": r.discoverable_lock_airgap_verified,
                "hid_keyboard_mitm_verified": r.hid_keyboard_mitm_verified,
                "a2dp_hfp_lifecycle_verified": r.a2dp_hfp_lifecycle_verified,
                "gamepad_coex_verified": r.gamepad_coex_verified,
                "codec_crc_verified": r.codec_crc_verified,
                "detail": r.detail,
            })
        });
        (st.queries, cfg, dec, selftest)
    };

    let out = json!({
        "ok": true,
        "queries": queries,
        "codec": {
            "magic": "CRNBLU01",
            "version": BT_POLICY_VERSION,
            "generation": cfg.generation,
        },
        "security_invariants": {
            "lock_screen_pairing_blocked": true,
            "hid_keyboard_mitm_required": true,
            "zero_broadcast_bd_addr_rejected": true,
            "max_discoverable_timeout_secs": MAX_DISCOVERABLE_TIMEOUT_SECS,
            "plaintext_link_keys_persisted": false,
        },
        "policy": {
            "radio_enabled": cfg.radio_enabled,
            "auto_reconnect": cfg.auto_reconnect,
            "auto_switch_hfp_on_call": cfg.auto_switch_hfp_on_call,
            "require_mitm_for_hid": cfg.require_mitm_for_hid,
            "discoverable_timeout_secs": cfg.discoverable_timeout_secs,
            "bonded_devices_count": cfg.bonded_devices.len(),
        },
        "live_environment": {
            "lock_screen_active": lock_screen_active,
            "airgap_enabled": airgap_enabled,
            "pairing_currently_permitted": cfg.radio_enabled && !lock_screen_active && !airgap_enabled,
            "wifi_available": wifi_available,
            "wifi_freq_mhz": wifi_freq_mhz,
            "wifi_band_ghz": wifi_band_ghz,
            "vr_streaming_active": vr_streaming_active,
            "audio_muted": audio_snap.cfg.muted,
            "audio_profile": coex_decision.audio_profile.as_str(),
            "default_idle_audio_profile": BtAudioProfile::A2dpHighQuality.as_str(),
            "latency_mode": coex_decision.latency_mode.as_str(),
            "coex_warning": coex_decision.coex_warning.as_str(),
        },
        "last_selftest": last_selftest,
    })
    .to_string();
    format!("{out}\n")
}

/// Runs the built-in Bluetooth security, `A2DP`/`HFP`, coexistence, and `CRNBLU01` self-test
/// (`POST /bluetooth/policy/selftest`).
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let body = format!("{}\n", report.to_json());
    {
        let mut st = BLUETOOTH_POLICY_STATE.lock();
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
