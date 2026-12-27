use cranos_runtime::acpi_events::Event;
use cranos_runtime::acpi_sleep::{
    HardwareButtonAction, SLEEP_BUTTON_STATUS, power_ports, route_hardware_button_event,
};
use cranos_runtime::battery_power_policy::{
    LidAction, LidClosePolicy, LidCloseStateMachine, PowerSource,
};
use cranos_runtime::idle::Idle;

fn sample_fadt(flags: u32) -> Vec<u8> {
    let mut fadt = vec![0u8; 276];
    fadt[..4].copy_from_slice(b"FACP");
    fadt[48..52].copy_from_slice(&0xB2_u32.to_le_bytes());
    fadt[52] = 0xA0;
    fadt[56..60].copy_from_slice(&0x600_u32.to_le_bytes());
    fadt[64..68].copy_from_slice(&0x604_u32.to_le_bytes());
    fadt[88] = 4;
    fadt[89] = 2;
    fadt[112..116].copy_from_slice(&flags.to_le_bytes());
    fadt
}

#[test]
fn fixed_sleep_button_follows_fadt_slp_button_flag_and_status_port() {
    assert_eq!(SLEEP_BUTTON_STATUS, 1 << 9);

    // Bit 4 (PWR_BUTTON) and bit 5 (SLP_BUTTON) clear => both fixed-feature buttons exist.
    let both = power_ports(&sample_fadt(0)).unwrap();
    assert!(both.fixed_button);
    assert!(both.fixed_sleep_button);

    // Bit 5 set => control-method sleep button (no PM1_STS fixed sleep button).
    let cm_sleep = power_ports(&sample_fadt(1 << 5)).unwrap();
    assert!(cm_sleep.fixed_button);
    assert!(!cm_sleep.fixed_sleep_button);

    // Bit 4 set, bit 5 clear => control-method power button, fixed sleep button.
    let fixed_sleep_only = power_ports(&sample_fadt(1 << 4)).unwrap();
    assert!(!fixed_sleep_only.fixed_button);
    assert!(fixed_sleep_only.fixed_sleep_button);

    // Without PM1_STS status_a, neither fixed button is advertised.
    let mut no_sts = sample_fadt(0);
    no_sts[88] = 0;
    let ports = power_ports(&no_sts).unwrap();
    assert!(!ports.fixed_button);
    assert!(!ports.fixed_sleep_button);
}

#[test]
fn hardware_button_routing_covers_power_sleep_and_lid_across_lock_states() {
    // Power button opens shutdown dialog when unlocked, ignored when locked.
    assert_eq!(
        route_hardware_button_event(Event::PowerButton, false, LidAction::SuspendS3),
        HardwareButtonAction::AskPowerOff
    );
    assert_eq!(
        route_hardware_button_event(Event::PowerButton, true, LidAction::SuspendS3),
        HardwareButtonAction::None
    );

    // Dedicated sleep button always enters S3 (which locks on entry if password-protected).
    assert_eq!(
        route_hardware_button_event(Event::SleepButton, false, LidAction::Ignore),
        HardwareButtonAction::SleepS3
    );
    assert_eq!(
        route_hardware_button_event(Event::SleepButton, true, LidAction::Ignore),
        HardwareButtonAction::SleepS3
    );

    // Lid events follow the evaluated clamshell-aware LidAction policy.
    assert_eq!(
        route_hardware_button_event(Event::Lid, false, LidAction::SuspendS3),
        HardwareButtonAction::SleepS3
    );
    assert_eq!(
        route_hardware_button_event(Event::Lid, true, LidAction::SuspendS3),
        HardwareButtonAction::SleepS3
    );
    assert_eq!(
        route_hardware_button_event(Event::Lid, false, LidAction::LockAndBlankInternal),
        HardwareButtonAction::LockAndBlank
    );
    assert_eq!(
        route_hardware_button_event(Event::Lid, false, LidAction::ClamshellKeepAwake),
        HardwareButtonAction::None
    );
    assert_eq!(
        route_hardware_button_event(Event::Lid, false, LidAction::Ignore),
        HardwareButtonAction::None
    );
    assert_eq!(
        route_hardware_button_event(Event::Lid, false, LidAction::PowerOff),
        HardwareButtonAction::AskPowerOff
    );
    assert_eq!(
        route_hardware_button_event(Event::Lid, true, LidAction::PowerOff),
        HardwareButtonAction::LockAndBlank
    );

    // Brightness keys never trigger power actions.
    assert_eq!(
        route_hardware_button_event(Event::Brighter, false, LidAction::SuspendS3),
        HardwareButtonAction::None
    );
    assert_eq!(
        route_hardware_button_event(Event::Darker, false, LidAction::SuspendS3),
        HardwareButtonAction::None
    );
}

#[test]
fn lid_policy_clamshell_and_idle_darken_behave_fail_safe() {
    let policy = LidClosePolicy::default();
    let mut sm = LidCloseStateMachine::new();

    // Battery lid close -> S3 sleep.
    let bat = sm.evaluate(true, PowerSource::OnBattery, false, &policy);
    assert_eq!(
        route_hardware_button_event(Event::Lid, false, bat.action),
        HardwareButtonAction::SleepS3
    );

    // AC without external monitor -> lock and blank internal panel.
    let ac_internal = sm.evaluate(true, PowerSource::AcPlugged, false, &policy);
    assert_eq!(
        route_hardware_button_event(Event::Lid, false, ac_internal.action),
        HardwareButtonAction::LockAndBlank
    );

    // AC with external monitor -> clamshell keep awake, then unplug triggers fail-safe S3.
    let clamshell = sm.evaluate(true, PowerSource::AcPlugged, true, &policy);
    assert!(clamshell.clamshell_active);
    assert_eq!(
        route_hardware_button_event(Event::Lid, false, clamshell.action),
        HardwareButtonAction::None
    );
    let unplugged = sm.evaluate(true, PowerSource::AcPlugged, false, &policy);
    assert!(unplugged.triggered_safety_unplug_suspend);
    assert_eq!(
        route_hardware_button_event(Event::Lid, false, unplugged.action),
        HardwareButtonAction::SleepS3
    );

    // Idle::darken blanks display immediately and wakes cleanly on user activity.
    let mut idle = Idle::new();
    assert!(!idle.is_dark());
    assert!(idle.darken());
    assert!(idle.is_dark());
    assert!(!idle.darken());
    assert!(idle.used(1_000));
    assert!(!idle.is_dark());
}
