use cranos_runtime::battery_power_policy::{
    AcPowerPreferences, BATTERY_POLICY_MAGIC, BatteryCriticalMonitor, BatteryCriticalStage,
    BatteryPolicyError, BatteryPowerAdaptationConfig, BatteryPowerPolicyConfig, ChargeAction,
    ChargeGovernor, ChargeProfile, ChargeThresholds, CriticalBatteryAction,
    CriticalBatteryThresholds, EmergencyShutdownMode, LidAction, LidClosePolicy,
    LidCloseStateMachine, PowerProfileArbiter, PowerSource, run_selftest,
};

#[test]
fn charge_threshold_hysteresis_and_boost_once_auto_revert() {
    // StationaryDesk 55/60 hysteresis prevents rapid toggling around 60%.
    let mut gov = ChargeGovernor::new(ChargeProfile::StationaryDesk).unwrap();
    let d0 = gov.evaluate(true, 55);
    assert!(d0.charge_enabled);
    assert_eq!(d0.action, ChargeAction::ChargeToLimit);
    assert_eq!(d0.thresholds, ChargeThresholds::new(55, 60).unwrap());

    assert!(gov.evaluate(true, 58).charge_enabled);
    assert!(gov.evaluate(true, 59).charge_enabled);

    let stop = gov.evaluate(true, 60);
    assert!(!stop.charge_enabled);
    assert_eq!(stop.action, ChargeAction::InhibitAtCeiling);

    // Drooping back to 59..=56 stays inhibited inside hysteresis band until <= 55%!
    for pct in [59u8, 58, 57, 56] {
        let hold = gov.evaluate(true, pct);
        assert!(!hold.charge_enabled, "pct={pct} must hold inhibit");
        assert_eq!(hold.action, ChargeAction::HoldHysteresisInhibit);
    }
    assert!(gov.evaluate(true, 55).charge_enabled);

    // BalancedHealth 75/80 & FullCapacity 95/100 presets.
    assert_eq!(
        ChargeProfile::BalancedHealth.thresholds(),
        ChargeThresholds::new(75, 80).unwrap()
    );
    assert_eq!(
        ChargeProfile::FullCapacity.thresholds(),
        ChargeThresholds::new(95, 100).unwrap()
    );

    // BoostOnceToFull cycle 1: reaches 100% and auto-reverts to BalancedHealth (75/80).
    gov.set_base_profile(ChargeProfile::BalancedHealth).unwrap();
    gov.trigger_boost_once();
    assert_eq!(gov.active_profile(), ChargeProfile::BoostOnceToFull);
    let boosting = gov.evaluate(true, 96);
    assert!(boosting.charge_enabled);
    assert!(boosting.boost_active);

    let finished = gov.evaluate(true, 100);
    assert!(!finished.charge_enabled);
    assert!(!finished.boost_active);
    assert!(finished.reverted_from_boost);
    assert_eq!(finished.active_profile, ChargeProfile::BalancedHealth);
    assert!(!gov.evaluate(true, 79).charge_enabled);

    // BoostOnceToFull cycle 2: auto-reverts immediately when unplugged!
    gov.set_base_profile(ChargeProfile::StationaryDesk).unwrap();
    gov.trigger_boost_once();
    assert!(gov.evaluate(true, 70).charge_enabled);
    let unplugged = gov.evaluate(false, 84);
    assert!(!unplugged.charge_enabled);
    assert!(!unplugged.boost_active);
    assert!(unplugged.reverted_from_boost);
    assert_eq!(unplugged.active_profile, ChargeProfile::StationaryDesk);
    assert!(!gov.evaluate(true, 80).charge_enabled);

    // Invalid threshold rejection checks.
    assert_eq!(
        ChargeThresholds::new(39, 50),
        Err(BatteryPolicyError::InvalidChargeThresholds)
    );
    assert_eq!(
        ChargeThresholds::new(96, 100),
        Err(BatteryPolicyError::InvalidChargeThresholds)
    );
    assert_eq!(
        ChargeThresholds::new(40, 49),
        Err(BatteryPolicyError::InvalidChargeThresholds)
    );
    assert_eq!(
        ChargeThresholds::new(76, 80), // < 5% hysteresis!
        Err(BatteryPolicyError::InvalidChargeThresholds)
    );
    assert_eq!(
        ChargeThresholds::new(60, 101),
        Err(BatteryPolicyError::InvalidChargeThresholds)
    );
    assert_eq!(
        ChargeGovernor::new(ChargeProfile::BoostOnceToFull),
        Err(BatteryPolicyError::BoostCannotBePersisted)
    );
}

#[test]
fn ac_dc_auto_adaptation_lossless_restore_and_loose_plug_debounce() {
    let custom_ac = AcPowerPreferences {
        refresh_hz: 165,
        brightness_pct: 92,
        pause_background_jobs: false,
        gpu_power_cap_watts: 120,
        llm_power_cap_watts: 95,
    };
    let adapt_cfg = BatteryPowerAdaptationConfig {
        battery_refresh_cap_hz: 60,
        battery_brightness_clamp_pct: 50,
        battery_pause_background_jobs: true,
        battery_gpu_power_cap_watts: 35,
        battery_llm_power_cap_watts: 25,
        ac_debounce_ms: 1_500,
    };
    let mut arbiter =
        PowerProfileArbiter::new(adapt_cfg, PowerSource::AcPlugged, custom_ac).unwrap();

    // Loose AC plug jitter (< 1500 ms) must not switch display/GPU power modes!
    let j0 = arbiter.evaluate(PowerSource::OnBattery, 1_000, false);
    assert_eq!(j0.committed_source, PowerSource::AcPlugged);
    assert!(j0.debounced_pending_transition);
    assert_eq!(j0.display_refresh_hz, 165);

    let j1 = arbiter.evaluate(PowerSource::OnBattery, 2_200, false);
    assert_eq!(j1.committed_source, PowerSource::AcPlugged);
    assert!(j1.debounced_pending_transition);

    let j_back = arbiter.evaluate(PowerSource::AcPlugged, 2_300, false);
    assert_eq!(j_back.committed_source, PowerSource::AcPlugged);
    assert!(!j_back.debounced_pending_transition);

    // Real unplug held past 1500 ms transitions smoothly to battery caps.
    let _ = arbiter.evaluate(PowerSource::OnBattery, 3_000, false);
    let on_bat = arbiter.evaluate(PowerSource::OnBattery, 4_600, false);
    assert_eq!(on_bat.committed_source, PowerSource::OnBattery);
    assert_eq!(on_bat.display_refresh_hz, 60);
    assert_eq!(on_bat.brightness_pct, 50);
    assert!(on_bat.pause_background_jobs);
    assert_eq!(on_bat.gpu_power_cap_watts, 35);
    assert_eq!(on_bat.llm_power_cap_watts, 25);

    // VR override preserves high refresh rate while keeping battery brightness/power clamp.
    let vr_bat = arbiter.evaluate(PowerSource::OnBattery, 5_000, true);
    assert_eq!(vr_bat.display_refresh_hz, 165);
    assert_eq!(vr_bat.brightness_pct, 50);
    assert_eq!(vr_bat.gpu_power_cap_watts, 35);

    // Re-plugging AC after debounce losslessly restores prior AC preferences!
    let _ = arbiter.evaluate(PowerSource::AcPlugged, 6_000, false);
    let ac_restored = arbiter.evaluate(PowerSource::AcPlugged, 7_600, false);
    assert_eq!(ac_restored.committed_source, PowerSource::AcPlugged);
    assert!(ac_restored.restored_saved_ac_prefs);
    assert_eq!(ac_restored.display_refresh_hz, 165);
    assert_eq!(ac_restored.brightness_pct, 92);
    assert!(!ac_restored.pause_background_jobs);
    assert_eq!(ac_restored.gpu_power_cap_watts, 120);
    assert_eq!(ac_restored.llm_power_cap_watts, 95);
}

#[test]
fn clamshell_lid_policy_and_surprise_hdmi_unplug_safety_suspend() {
    let policy = LidClosePolicy::default();
    let mut lid = LidCloseStateMachine::new();

    // Open lid stays active cleanly.
    let open = lid.evaluate(false, PowerSource::OnBattery, false, &policy);
    assert_eq!(open.action, LidAction::Ignore);
    assert!(!open.internal_panel_blanked);
    assert!(!open.clamshell_active);

    // Closing lid on battery suspends immediately.
    let bat_close = lid.evaluate(true, PowerSource::OnBattery, true, &policy);
    assert_eq!(bat_close.action, LidAction::SuspendS3);
    assert!(!bat_close.clamshell_active);
    assert!(bat_close.internal_panel_blanked);

    // Open lid, plug AC + external HDMI, close lid -> ClamshellKeepAwake with internal panel off.
    let _ = lid.evaluate(false, PowerSource::AcPlugged, true, &policy);
    let clamshell = lid.evaluate(true, PowerSource::AcPlugged, true, &policy);
    assert_eq!(clamshell.action, LidAction::ClamshellKeepAwake);
    assert!(clamshell.clamshell_active);
    assert!(clamshell.internal_panel_blanked);
    assert!(!clamshell.triggered_safety_unplug_suspend);

    // Surprise HDMI unplug while lid remains closed MUST immediately suspend to prevent bag overheat!
    let hdmi_unplugged = lid.evaluate(true, PowerSource::AcPlugged, false, &policy);
    assert!(hdmi_unplugged.triggered_safety_unplug_suspend);
    assert_eq!(hdmi_unplugged.action, LidAction::SuspendS3);
    assert!(!hdmi_unplugged.clamshell_active);
    assert!(hdmi_unplugged.internal_panel_blanked);

    // Without external display on AC, lid close locks & blanks internal display instead of clamshell.
    let _ = lid.evaluate(false, PowerSource::AcPlugged, false, &policy);
    let ac_no_ext = lid.evaluate(true, PowerSource::AcPlugged, false, &policy);
    assert_eq!(ac_no_ext.action, LidAction::LockAndBlankInternal);
    assert!(!ac_no_ext.clamshell_active);

    // Reject unsafe lid configurations at validation time.
    let unsafe_bat = LidClosePolicy {
        on_battery: LidAction::ClamshellKeepAwake,
        ..LidClosePolicy::default()
    };
    assert_eq!(
        unsafe_bat.validate(),
        Err(BatteryPolicyError::UnsafeLidPolicy)
    );
    let unsafe_no_ext = LidClosePolicy {
        on_ac_no_external_display: LidAction::ClamshellKeepAwake,
        ..LidClosePolicy::default()
    };
    assert_eq!(
        unsafe_no_ext.validate(),
        Err(BatteryPolicyError::UnsafeLidPolicy)
    );
    let unsafe_unplug = LidClosePolicy {
        external_unplug_fallback: LidAction::Ignore,
        ..LidClosePolicy::default()
    };
    assert_eq!(
        unsafe_unplug.validate(),
        Err(BatteryPolicyError::UnsafeLidPolicy)
    );
}

#[test]
fn critical_battery_flush_ladder_ac_rescue_crnpwr01_codec_and_selftest() {
    let mut mon = BatteryCriticalMonitor::new(
        CriticalBatteryThresholds::default(),
        EmergencyShutdownMode::PowerOff,
    )
    .unwrap();
    assert_eq!(mon.evaluate(false, 25), CriticalBatteryAction::None);
    assert_eq!(mon.stage(), BatteryCriticalStage::Nominal);

    assert_eq!(
        mon.evaluate(false, 15),
        CriticalBatteryAction::ShowLowBatteryWarning
    );
    assert_eq!(mon.stage(), BatteryCriticalStage::LowWarning);

    // Slight voltage rebound inside hysteresis stays warned; above 15+2=17 clears back to Nominal.
    assert_eq!(
        mon.evaluate(false, 16),
        CriticalBatteryAction::ShowLowBatteryWarning
    );
    assert_eq!(mon.evaluate(false, 17), CriticalBatteryAction::None);
    assert_eq!(mon.stage(), BatteryCriticalStage::Nominal);

    // Sudden sag straight from 20% -> 2%: MUST emit FlushAllContainersAndFiles BEFORE Emergency!
    assert_eq!(
        mon.evaluate(false, 2),
        CriticalBatteryAction::FlushAllContainersAndFiles
    );
    assert_eq!(mon.stage(), BatteryCriticalStage::FlushSnapshots);
    // Repeated poll before flush completes still keeps flushing, never skips flush!
    assert_eq!(
        mon.evaluate(false, 1),
        CriticalBatteryAction::FlushAllContainersAndFiles
    );

    mon.confirm_flush_complete();
    assert_eq!(
        mon.evaluate(false, 2),
        CriticalBatteryAction::EmergencySuspendOrPowerOff(EmergencyShutdownMode::PowerOff)
    );
    assert_eq!(mon.stage(), BatteryCriticalStage::EmergencyShutdown);

    // Plugging AC rescues cleanly back to Nominal!
    assert_eq!(
        mon.evaluate(true, 2),
        CriticalBatteryAction::RescueAbortedOnAc
    );
    assert_eq!(mon.stage(), BatteryCriticalStage::Nominal);

    // Reject non-monotonic critical thresholds.
    assert_eq!(
        CriticalBatteryThresholds {
            warn_pct: 15,
            flush_snapshots_pct: 6,
            emergency_action_pct: 6,
            recovery_hysteresis_pct: 2,
        }
        .validate(),
        Err(BatteryPolicyError::InvalidCriticalThresholds)
    );

    // CRNPWR01 binary codec round-trip + tamper/truncation/magic fail-closed tests.
    let cfg = BatteryPowerPolicyConfig {
        generation: 19,
        charge_profile: ChargeProfile::Custom(ChargeThresholds::new(50, 75).unwrap()),
        adaptation: BatteryPowerAdaptationConfig {
            battery_refresh_cap_hz: 72,
            battery_brightness_clamp_pct: 65,
            battery_pause_background_jobs: true,
            battery_gpu_power_cap_watts: 45,
            battery_llm_power_cap_watts: 30,
            ac_debounce_ms: 2_000,
        },
        lid_policy: LidClosePolicy {
            on_battery: LidAction::SuspendS3,
            on_ac_no_external_display: LidAction::LockAndBlankInternal,
            on_ac_with_external_display: LidAction::ClamshellKeepAwake,
            external_unplug_fallback: LidAction::LockAndBlankInternal,
        },
        critical_thresholds: CriticalBatteryThresholds::default(),
        emergency_mode: EmergencyShutdownMode::PowerOff,
    };
    let encoded = cfg.encode().unwrap();
    assert_eq!(&encoded[..8], BATTERY_POLICY_MAGIC);
    assert_eq!(BatteryPowerPolicyConfig::decode(&encoded), Ok(cfg));

    let mut bad_crc = encoded.clone();
    bad_crc[10] ^= 0x01;
    let (fallback, err) = BatteryPowerPolicyConfig::decode_or_default(&bad_crc);
    assert_eq!(err, Some(BatteryPolicyError::CorruptCrc));
    assert_eq!(fallback, BatteryPowerPolicyConfig::default());

    let mut trunc = encoded.clone();
    trunc.truncate(16);
    assert_eq!(
        BatteryPowerPolicyConfig::decode(&trunc),
        Err(BatteryPolicyError::Truncated)
    );

    let mut extra = encoded;
    extra.push(0xFF);
    assert_eq!(
        BatteryPowerPolicyConfig::decode(&extra),
        Err(BatteryPolicyError::CorruptCrc)
    );

    // Built-in deterministic selftest passes cleanly.
    let report = run_selftest();
    assert!(report.passed, "selftest failed: {}", report.detail);
    assert!(report.charge_hysteresis_verified);
    assert!(report.boost_once_revert_verified);
    assert!(report.ac_dc_adaptation_verified);
    assert!(report.clamshell_unplug_suspend_verified);
    assert!(report.critical_flush_ladder_verified);
    assert!(report.codec_crc_verified);
    assert!(report.to_json().contains("\"ok\":true"));
}
