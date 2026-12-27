//! Kernel status and self-test diagnostics wrapper for
//! [`cranos_runtime::bluetooth_device_policy`].

use alloc::string::String;

use cranos_runtime::bluetooth_device_policy::{
    AudioCoexInput, BtPolicySelftestReport, DEFAULT_DISCOVERABLE_TIMEOUT_SECS,
    evaluate_audio_and_coex, run_selftest, wifi_band_from_freq_mhz,
};
use cranos_runtime::kernel_policy_tail_hotpath::{
    BluetoothPolicyKernelView, parse_wifi_status_fields, write_bluetooth_policy_selftest_json,
    write_bluetooth_policy_status_json,
};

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
    let wifi_raw = wifi::status_json();
    let (wifi_available, wifi_freq_mhz) = parse_wifi_status_fields(&wifi_raw);
    let wifi_band_ghz = if wifi_available {
        wifi_band_from_freq_mhz(wifi_freq_mhz)
    } else {
        0
    };

    let mut out = String::with_capacity(1024);
    {
        let mut st = BLUETOOTH_POLICY_STATE.lock();
        st.queries = st.queries.saturating_add(1);
        let input = AudioCoexInput {
            airgap_enabled,
            radio_enabled: st.radio_enabled,
            headphones_connected: false,
            speaker_connected: false,
            gamepad_connected: false,
            active_voice_call: false,
            voice_call_needs_bt_mic: false,
            hardware_mic_muted: audio_snap.cfg.muted,
            wifi_band_ghz,
            vr_streaming_active,
        };
        let coex_decision =
            evaluate_audio_and_coex(st.radio_enabled, st.auto_switch_hfp_on_call, &input);
        write_bluetooth_policy_status_json(
            &mut out,
            &BluetoothPolicyKernelView {
                queries: st.queries,
                generation: st.config_generation,
                radio_enabled: st.radio_enabled,
                auto_reconnect: st.auto_reconnect,
                auto_switch_hfp_on_call: st.auto_switch_hfp_on_call,
                require_mitm_for_hid: st.require_mitm_for_hid,
                discoverable_timeout_secs: st.discoverable_timeout_secs,
                bonded_devices_count: 0,
                lock_screen_active,
                airgap_enabled,
                wifi_available,
                wifi_freq_mhz,
                wifi_band_ghz,
                vr_streaming_active,
                audio_muted: audio_snap.cfg.muted,
                coex_decision,
                last_selftest: st.last_selftest.as_ref(),
            },
        );
    }
    out
}

/// Runs the built-in Bluetooth security, `A2DP`/`HFP`, coexistence, and `CRNBLU01` self-test
/// (`POST /bluetooth/policy/selftest`).
pub fn selftest_json() -> Result<String, String> {
    let report = run_selftest();
    let passed = report.passed;
    let mut body = String::with_capacity(384);
    write_bluetooth_policy_selftest_json(&mut body, &report);
    {
        let mut st = BLUETOOTH_POLICY_STATE.lock();
        st.last_selftest = Some(report);
    }
    if passed { Ok(body) } else { Err(body) }
}
