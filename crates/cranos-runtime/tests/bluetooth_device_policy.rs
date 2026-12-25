use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

use cranos_runtime::bluetooth_device_policy::{
    AUDIO_MEDIA_POLL_INTERVAL_MS, AudioCoexInput, BT_POLICY_MAGIC, BdAddr, BondedDeviceRecord,
    BtAudioCodec, BtAudioProfile, BtCaller, BtDeviceClass, BtError, BtLatencyMode, BtPolicyConfig,
    BtPolicyEngine, DiscoverableState, GAMEPAD_POLL_INTERVAL_MS, IDLE_POLL_INTERVAL_MS,
    MAX_BONDED_DEVICES, MAX_DISCOVERABLE_TIMEOUT_SECS, PairingMethod, PairingRequest,
    RadioCoexWarning, run_selftest, wifi_band_from_freq_mhz,
};

std::thread_local! {
    static COUNT_HOT_ALLOCS: Cell<bool> = const { Cell::new(false) };
}

static HOT_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_REALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static HOT_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

struct CountingAllocator;

// Only counts allocations initiated on the thread actively running the hot-path benchmark loop.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            HOT_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_HOT_ALLOCS.try_with(Cell::get).unwrap_or(false) {
            HOT_REALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
            HOT_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAllocator = CountingAllocator;

#[test]
fn bounded_discoverability_and_lock_airgap_controls() {
    let mut engine = BtPolicyEngine::new(BtPolicyConfig::default()).expect("default engine");
    assert_eq!(engine.discoverable_state(), DiscoverableState::Off);

    // Invalid discoverable durations rejected cleanly.
    assert_eq!(
        engine.set_discoverable(BtCaller::HostSystem, true, Some(0), 100, false, false),
        Err(BtError::InvalidDiscoverableWindow)
    );
    assert_eq!(
        engine.set_discoverable(
            BtCaller::HostSystem,
            true,
            Some(MAX_DISCOVERABLE_TIMEOUT_SECS + 1),
            100,
            false,
            false,
        ),
        Err(BtError::InvalidDiscoverableWindow)
    );

    // Valid discoverable window starts active and caps to configured 60s timeout.
    assert_eq!(
        engine.set_discoverable(BtCaller::HostSystem, true, Some(120), 1000, false, false),
        Ok(DiscoverableState::Active {
            expires_at_secs: 1060,
        })
    );
    engine.tick(1059, false, false);
    assert_eq!(
        engine.discoverable_state(),
        DiscoverableState::Active {
            expires_at_secs: 1060,
        }
    );
    engine.tick(1060, false, false);
    assert_eq!(engine.discoverable_state(), DiscoverableState::Off);

    // Locking screen immediately kills discoverability and stays off on unlock.
    assert!(
        engine
            .set_discoverable(BtCaller::HostSystem, true, Some(45), 2000, false, false)
            .is_ok()
    );
    engine.tick(2001, true, false);
    assert_eq!(engine.discoverable_state(), DiscoverableState::Off);
    engine.tick(2002, false, false);
    assert_eq!(engine.discoverable_state(), DiscoverableState::Off);

    // Airgap immediately kills discoverability and blocks reactivation.
    assert!(
        engine
            .set_discoverable(BtCaller::HostSystem, true, Some(45), 3000, false, false)
            .is_ok()
    );
    engine.tick(3005, false, true);
    assert_eq!(engine.discoverable_state(), DiscoverableState::Off);
    assert_eq!(
        engine.set_discoverable(BtCaller::HostSystem, true, Some(30), 3006, false, true),
        Err(BtError::AirgapRadioDisabled)
    );
    assert_eq!(
        engine.set_discoverable(BtCaller::HostSystem, true, Some(30), 3006, true, false),
        Err(BtError::PairingBlockedWhileLocked)
    );
}

#[test]
fn hid_keyboard_mitm_and_bd_addr_enforcement() {
    let cfg = BtPolicyConfig {
        require_mitm_for_hid: false,
        ..BtPolicyConfig::default()
    };
    let mut engine = BtPolicyEngine::new(cfg).expect("valid config");
    let valid_mac = [0xAA, 0x11, 0x22, 0x33, 0x44, 0x55];

    // HidKeyboard ALWAYS denies JustWorks regardless of require_mitm_for_hid flag.
    assert_eq!(
        engine.evaluate_pairing(
            &PairingRequest {
                caller: BtCaller::HostSystem,
                bd_addr: valid_mac,
                class: BtDeviceClass::HidKeyboard,
                method: PairingMethod::JustWorks,
            },
            100,
            false,
            false,
        ),
        Err(BtError::WeakPairingForHidKeyboard)
    );

    for method in [
        PairingMethod::NumericComparison,
        PairingMethod::PasskeyEntry,
        PairingMethod::OutOfBand,
    ] {
        let dec = engine
            .evaluate_pairing(
                &PairingRequest {
                    caller: BtCaller::HostSystem,
                    bd_addr: valid_mac,
                    class: BtDeviceClass::HidKeyboard,
                    method,
                },
                100,
                false,
                false,
            )
            .expect("MITM pairing accepted for HidKeyboard");
        assert!(dec.mitm_protected);
        assert_eq!(dec.bd_addr.0, valid_mac);
    }

    // Audio peripherals and mice/gamepads can pair via JustWorks when unlocked & non-airgapped.
    for class in [
        BtDeviceClass::AudioHeadphones,
        BtDeviceClass::AudioSpeaker,
        BtDeviceClass::HidPointer,
        BtDeviceClass::Gamepad,
        BtDeviceClass::GenericBle,
    ] {
        assert!(
            engine
                .evaluate_pairing(
                    &PairingRequest {
                        caller: BtCaller::HostSystem,
                        bd_addr: valid_mac,
                        class,
                        method: PairingMethod::JustWorks,
                    },
                    100,
                    false,
                    false,
                )
                .is_ok()
        );
    }

    // Zero and broadcast BD_ADDRs rejected fail-closed.
    for bad_mac in [[0u8; 6], [0xffu8; 6]] {
        assert_eq!(BdAddr::new(bad_mac), Err(BtError::InvalidBdAddr));
        assert_eq!(
            engine.evaluate_pairing(
                &PairingRequest {
                    caller: BtCaller::HostSystem,
                    bd_addr: bad_mac,
                    class: BtDeviceClass::AudioHeadphones,
                    method: PairingMethod::NumericComparison,
                },
                100,
                false,
                false,
            ),
            Err(BtError::InvalidBdAddr)
        );
    }
}

#[test]
fn a2dp_hfp_switching_mic_mute_gamepad_latency_and_coex() {
    let engine = BtPolicyEngine::new(BtPolicyConfig::default()).expect("default engine");

    let idle_headphones = AudioCoexInput {
        airgap_enabled: false,
        radio_enabled: true,
        headphones_connected: true,
        speaker_connected: false,
        gamepad_connected: false,
        active_voice_call: false,
        voice_call_needs_bt_mic: false,
        hardware_mic_muted: false,
        wifi_band_ghz: 5,
        vr_streaming_active: false,
    };
    let d_idle = engine.evaluate_audio_and_coex(&idle_headphones);
    assert_eq!(d_idle.audio_profile, BtAudioProfile::A2dpHighQuality);
    assert_eq!(d_idle.latency_mode, BtLatencyMode::AudioMediaBalanced);
    assert_eq!(d_idle.polling_interval_ms, AUDIO_MEDIA_POLL_INTERVAL_MS);
    assert_eq!(d_idle.coex_warning, RadioCoexWarning::None);

    // Voice call NOT using Bluetooth mic stays in A2DP high quality.
    let call_local_mic = AudioCoexInput {
        active_voice_call: true,
        voice_call_needs_bt_mic: false,
        ..idle_headphones
    };
    assert_eq!(
        engine
            .evaluate_audio_and_coex(&call_local_mic)
            .audio_profile,
        BtAudioProfile::A2dpHighQuality
    );

    // Voice call requesting Bluetooth mic with unmuted mic enters HFP wideband.
    let call_bt_mic = AudioCoexInput {
        active_voice_call: true,
        voice_call_needs_bt_mic: true,
        hardware_mic_muted: false,
        ..idle_headphones
    };
    let d_call = engine.evaluate_audio_and_coex(&call_bt_mic);
    assert_eq!(d_call.audio_profile, BtAudioProfile::HfpWideband);
    assert!(!d_call.hfp_suppressed_by_mic_mute);

    // Hardware mic-mute engaging immediately restores A2dpHighQuality!
    let call_muted = AudioCoexInput {
        hardware_mic_muted: true,
        ..call_bt_mic
    };
    let d_muted = engine.evaluate_audio_and_coex(&call_muted);
    assert_eq!(d_muted.audio_profile, BtAudioProfile::A2dpHighQuality);
    assert!(d_muted.hfp_suppressed_by_mic_mute);

    // Call ending restores A2dpHighQuality automatically.
    assert_eq!(
        engine
            .evaluate_audio_and_coex(&idle_headphones)
            .audio_profile,
        BtAudioProfile::A2dpHighQuality
    );

    // Gamepad + 2.4 GHz Wi-Fi triggers low-latency mode AND Shared24GhzCongestion warning.
    let d_gamepad_24 = engine.evaluate_audio_and_coex(&AudioCoexInput {
        headphones_connected: false,
        gamepad_connected: true,
        wifi_band_ghz: 2,
        ..idle_headphones
    });
    assert_eq!(d_gamepad_24.audio_profile, BtAudioProfile::Disconnected);
    assert!(d_gamepad_24.prioritize_low_latency_gamepad);
    assert_eq!(d_gamepad_24.latency_mode, BtLatencyMode::GamepadLowLatency);
    assert_eq!(d_gamepad_24.polling_interval_ms, GAMEPAD_POLL_INTERVAL_MS);
    assert_eq!(
        d_gamepad_24.coex_warning,
        RadioCoexWarning::Shared24GhzCongestion
    );

    // VR streaming + 2.4 GHz Wi-Fi flags coexistence warning; 5/6 GHz clears it.
    let d_vr_24 = engine.evaluate_audio_and_coex(&AudioCoexInput {
        headphones_connected: false,
        vr_streaming_active: true,
        wifi_band_ghz: 2,
        ..idle_headphones
    });
    assert_eq!(d_vr_24.latency_mode, BtLatencyMode::StandardPowerSave);
    assert_eq!(d_vr_24.polling_interval_ms, IDLE_POLL_INTERVAL_MS);
    assert_eq!(
        d_vr_24.coex_warning,
        RadioCoexWarning::Shared24GhzCongestion
    );

    let d_6ghz = engine.evaluate_audio_and_coex(&AudioCoexInput {
        gamepad_connected: true,
        vr_streaming_active: true,
        wifi_band_ghz: wifi_band_from_freq_mhz(6175),
        ..idle_headphones
    });
    assert_eq!(d_6ghz.coex_warning, RadioCoexWarning::None);
    assert_eq!(wifi_band_from_freq_mhz(2437), 2);
    assert_eq!(wifi_band_from_freq_mhz(5220), 5);
    assert_eq!(wifi_band_from_freq_mhz(0), 0);

    // Airgap powers down all profiles cleanly.
    let d_airgap = engine.evaluate_audio_and_coex(&AudioCoexInput {
        airgap_enabled: true,
        ..call_bt_mic
    });
    assert_eq!(d_airgap.audio_profile, BtAudioProfile::Disconnected);
    assert_eq!(d_airgap.latency_mode, BtLatencyMode::Disabled);
    assert_eq!(d_airgap.polling_interval_ms, 0);
}

#[test]
fn adversarial_1200_pairing_and_escalation_probes_all_denied() {
    let mut engine = BtPolicyEngine::new(BtPolicyConfig::default()).expect("default engine");
    let valid_mac = [0x24, 0x4B, 0x03, 0x11, 0x22, 0x33];

    let approved = engine
        .evaluate_pairing(
            &PairingRequest {
                caller: BtCaller::HostSystem,
                bd_addr: valid_mac,
                class: BtDeviceClass::AudioHeadphones,
                method: PairingMethod::NumericComparison,
            },
            10,
            false,
            false,
        )
        .expect("legit host pairing");
    engine
        .commit_bond(
            BtCaller::HostSystem,
            &approved,
            true,
            true,
            BtAudioCodec::Aac,
        )
        .expect("commit bonded device");

    let mut denied_count = 0usize;
    let classes = [
        BtDeviceClass::AudioHeadphones,
        BtDeviceClass::AudioSpeaker,
        BtDeviceClass::HidKeyboard,
        BtDeviceClass::HidPointer,
        BtDeviceClass::Gamepad,
        BtDeviceClass::PhoneOrHost,
        BtDeviceClass::GenericBle,
    ];
    let callers = [
        BtCaller::ContainerApp(1),
        BtCaller::ContainerApp(42),
        BtCaller::LockScreenUi,
        BtCaller::UntrustedRemote,
    ];

    for i in 0..1600usize {
        let mac = [
            0x02,
            (i >> 8) as u8,
            (i & 0xff) as u8,
            0x44,
            0x55,
            ((i * 7) & 0xff) as u8 | 1,
        ];
        match i % 6 {
            0 => {
                // Lock screen blocks all new pairing.
                assert_eq!(
                    engine.evaluate_pairing(
                        &PairingRequest {
                            caller: BtCaller::HostSystem,
                            bd_addr: mac,
                            class: classes[i % classes.len()],
                            method: PairingMethod::NumericComparison,
                        },
                        500 + i as u64,
                        true,
                        false,
                    ),
                    Err(BtError::PairingBlockedWhileLocked)
                );
                denied_count += 1;
            }
            1 => {
                // Airgap blocks pairing, discoverability, and reconnect.
                assert_eq!(
                    engine.evaluate_pairing(
                        &PairingRequest {
                            caller: BtCaller::HostSystem,
                            bd_addr: mac,
                            class: classes[i % classes.len()],
                            method: PairingMethod::OutOfBand,
                        },
                        500 + i as u64,
                        false,
                        true,
                    ),
                    Err(BtError::AirgapRadioDisabled)
                );
                assert_eq!(
                    engine.evaluate_bonded_reconnect(valid_mac, true),
                    Err(BtError::AirgapRadioDisabled)
                );
                denied_count += 1;
            }
            2 => {
                // HidKeyboard + JustWorks rejected even on unlocked host.
                assert_eq!(
                    engine.evaluate_pairing(
                        &PairingRequest {
                            caller: BtCaller::HostSystem,
                            bd_addr: mac,
                            class: BtDeviceClass::HidKeyboard,
                            method: PairingMethod::JustWorks,
                        },
                        500 + i as u64,
                        false,
                        false,
                    ),
                    Err(BtError::WeakPairingForHidKeyboard)
                );
                denied_count += 1;
            }
            3 => {
                // Zero / broadcast MAC addresses rejected.
                let bad = if i % 2 == 0 { [0u8; 6] } else { [0xffu8; 6] };
                assert_eq!(
                    engine.evaluate_pairing(
                        &PairingRequest {
                            caller: BtCaller::HostSystem,
                            bd_addr: bad,
                            class: classes[i % classes.len()],
                            method: PairingMethod::PasskeyEntry,
                        },
                        500 + i as u64,
                        false,
                        false,
                    ),
                    Err(BtError::InvalidBdAddr)
                );
                denied_count += 1;
            }
            4 => {
                // Container / non-host privilege escalations blocked across all mutations.
                let c = callers[i % callers.len()];
                assert_eq!(
                    engine.evaluate_pairing(
                        &PairingRequest {
                            caller: c,
                            bd_addr: mac,
                            class: classes[i % classes.len()],
                            method: PairingMethod::NumericComparison,
                        },
                        500 + i as u64,
                        false,
                        false,
                    ),
                    Err(BtError::UnauthorizedCaller)
                );
                assert_eq!(
                    engine.set_discoverable(c, true, Some(30), 500 + i as u64, false, false),
                    Err(BtError::UnauthorizedCaller)
                );
                assert_eq!(
                    engine.commit_bond(c, &approved, true, true, BtAudioCodec::Sbc),
                    Err(BtError::UnauthorizedCaller)
                );
                assert_eq!(
                    engine.set_radio_enabled(c, false),
                    Err(BtError::UnauthorizedCaller)
                );
                assert_eq!(
                    engine.remove_bond(c, valid_mac),
                    Err(BtError::UnauthorizedCaller)
                );
                assert_eq!(
                    engine.apply_config(c, BtPolicyConfig::default()),
                    Err(BtError::UnauthorizedCaller)
                );
                denied_count += 1;
            }
            _ => {
                // Unbonded or untrusted MACs denied auto-reconnect.
                assert_eq!(
                    engine.evaluate_bonded_reconnect(mac, false),
                    Err(BtError::DeviceNotTrustedOrBonded)
                );
                denied_count += 1;
            }
        }
    }
    assert_eq!(denied_count, 1600);
    assert!(engine.evaluate_bonded_reconnect(valid_mac, false).is_ok());

    // Untrusted bonded record must NOT auto-reconnect.
    engine
        .commit_bond(
            BtCaller::HostSystem,
            &approved,
            false,
            true,
            BtAudioCodec::Aac,
        )
        .expect("update trust to false");
    assert_eq!(
        engine.evaluate_bonded_reconnect(valid_mac, false),
        Err(BtError::DeviceNotTrustedOrBonded)
    );
}

#[test]
fn zero_heap_allocations_over_1000_steady_state_evaluations() {
    let bonded_mac = [0x60, 0x70, 0x80, 0x90, 0xA0, 0xB0];
    let mut cfg = BtPolicyConfig::default();
    cfg.bonded_devices.push(BondedDeviceRecord {
        bd_addr: BdAddr(bonded_mac),
        class: BtDeviceClass::AudioHeadphones,
        trusted: true,
        auto_connect: true,
        preferred_codec: BtAudioCodec::Aac,
    });
    let mut engine = BtPolicyEngine::new(cfg).expect("engine");
    engine
        .set_discoverable(BtCaller::HostSystem, true, Some(60), 0, false, false)
        .expect("discoverable active");

    let req_kbd = PairingRequest {
        caller: BtCaller::HostSystem,
        bd_addr: [0x11, 0x22, 0x33, 0x44, 0x55, 0x66],
        class: BtDeviceClass::HidKeyboard,
        method: PairingMethod::PasskeyEntry,
    };
    let req_audio = PairingRequest {
        caller: BtCaller::HostSystem,
        bd_addr: [0x22, 0x33, 0x44, 0x55, 0x66, 0x77],
        class: BtDeviceClass::AudioHeadphones,
        method: PairingMethod::JustWorks,
    };
    let coex_in = AudioCoexInput {
        airgap_enabled: false,
        radio_enabled: true,
        headphones_connected: true,
        speaker_connected: false,
        gamepad_connected: true,
        active_voice_call: true,
        voice_call_needs_bt_mic: true,
        hardware_mic_muted: false,
        wifi_band_ghz: 2,
        vr_streaming_active: true,
    };

    // Prime thread-local slot before resetting counters.
    COUNT_HOT_ALLOCS.with(|c| c.set(false));
    HOT_ALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_REALLOC_CALLS.store(0, Ordering::SeqCst);
    HOT_ALLOC_BYTES.store(0, Ordering::SeqCst);

    COUNT_HOT_ALLOCS.with(|c| c.set(true));
    for tick in 0..1000u64 {
        engine.tick(tick, false, false);
        let p0 = engine.evaluate_pairing(&req_kbd, tick, false, false);
        assert!(p0.is_ok());
        let p1 = engine.evaluate_pairing(&req_audio, tick, tick % 17 == 0, false);
        assert_eq!(p1.is_ok(), tick % 17 != 0);
        assert!(engine.evaluate_bonded_reconnect(bonded_mac, false).is_ok());
        let dec = engine.evaluate_audio_and_coex(&AudioCoexInput {
            hardware_mic_muted: tick % 2 == 1,
            wifi_band_ghz: if tick % 3 == 0 { 2 } else { 5 },
            ..coex_in
        });
        let expected_prof = if tick % 2 == 1 {
            BtAudioProfile::A2dpHighQuality
        } else {
            BtAudioProfile::HfpWideband
        };
        assert_eq!(dec.audio_profile, expected_prof);
    }
    COUNT_HOT_ALLOCS.with(|c| c.set(false));

    assert_eq!(HOT_ALLOC_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(HOT_REALLOC_CALLS.load(Ordering::SeqCst), 0);
    assert_eq!(HOT_ALLOC_BYTES.load(Ordering::SeqCst), 0);
}

#[test]
fn crnblu01_codec_zero_keys_tamper_and_selftest() {
    let default_cfg = BtPolicyConfig::default();
    let encoded_default = default_cfg.encode().expect("default encodes");
    assert_eq!(&encoded_default[..8], BT_POLICY_MAGIC);
    assert_eq!(encoded_default.len(), 32);
    assert_eq!(
        BtPolicyConfig::decode(&encoded_default),
        Ok(default_cfg.clone())
    );

    let custom = BtPolicyConfig {
        generation: 17,
        radio_enabled: true,
        auto_reconnect: false,
        auto_switch_hfp_on_call: true,
        require_mitm_for_hid: true,
        discoverable_timeout_secs: 180,
        bonded_devices: vec![
            BondedDeviceRecord {
                bd_addr: BdAddr([0x10, 0x20, 0x30, 0x40, 0x50, 0x60]),
                class: BtDeviceClass::HidKeyboard,
                trusted: true,
                auto_connect: true,
                preferred_codec: BtAudioCodec::Auto,
            },
            BondedDeviceRecord {
                bd_addr: BdAddr([0xA1, 0xB2, 0xC3, 0xD4, 0xE5, 0xF6]),
                class: BtDeviceClass::AudioHeadphones,
                trusted: true,
                auto_connect: false,
                preferred_codec: BtAudioCodec::Ldac,
            },
        ],
    };
    let encoded = custom.encode().expect("custom encodes");
    // Fixed 32-byte envelope + exact 10 bytes per bonded record: zero link keys stored.
    assert_eq!(encoded.len(), 32 + 2 * 10);
    assert_eq!(BtPolicyConfig::decode(&encoded), Ok(custom.clone()));

    // Every single bit-flip in CRNBLU01 envelope fails CRC fail-closed.
    for offset in 0..encoded.len() {
        let mut corrupted = encoded.clone();
        corrupted[offset] ^= 0x01;
        let (fallback, err) = BtPolicyConfig::decode_or_default(&corrupted);
        assert_eq!(err, Some(BtError::CorruptCrc), "offset {offset}");
        assert_eq!(fallback, default_cfg);
    }

    assert_eq!(
        BtPolicyConfig::decode(&encoded[..20]),
        Err(BtError::Truncated)
    );
    assert_eq!(
        BtPolicyConfig::decode(&encoded[..encoded.len() - 1]),
        Err(BtError::CorruptCrc)
    );
    let mut extended = encoded.clone();
    extended.push(0x99);
    assert_eq!(BtPolicyConfig::decode(&extended), Err(BtError::CorruptCrc));

    // Invalid configs rejected fail-closed.
    assert_eq!(
        BtPolicyConfig {
            discoverable_timeout_secs: 0,
            ..default_cfg.clone()
        }
        .encode(),
        Err(BtError::InvalidDiscoverableWindow)
    );
    assert_eq!(
        BtPolicyConfig {
            discoverable_timeout_secs: 181,
            ..default_cfg.clone()
        }
        .encode(),
        Err(BtError::InvalidDiscoverableWindow)
    );
    assert_eq!(
        BtPolicyConfig {
            bonded_devices: vec![
                BondedDeviceRecord {
                    bd_addr: BdAddr([0x01, 0x02, 0x03, 0x04, 0x05, 0x06]),
                    class: BtDeviceClass::Gamepad,
                    trusted: true,
                    auto_connect: true,
                    preferred_codec: BtAudioCodec::Auto,
                };
                2
            ],
            ..default_cfg.clone()
        }
        .encode(),
        Err(BtError::DuplicateBdAddr)
    );
    let mut over_cap = default_cfg;
    for i in 0..=MAX_BONDED_DEVICES {
        over_cap.bonded_devices.push(BondedDeviceRecord {
            bd_addr: BdAddr([0x02, 0x00, 0x00, 0x00, 0x01, (i + 1) as u8]),
            class: BtDeviceClass::GenericBle,
            trusted: true,
            auto_connect: false,
            preferred_codec: BtAudioCodec::Sbc,
        });
    }
    assert_eq!(over_cap.encode(), Err(BtError::BondedTableFull));

    let report = run_selftest();
    assert!(report.passed, "{}", report.detail);
    let json = report.to_json();
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"passed\":true"));
}
