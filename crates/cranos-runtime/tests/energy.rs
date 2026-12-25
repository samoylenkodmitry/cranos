use cranos_runtime::energy::EnergyMeter;

const SECOND: u64 = 1_000_000_000;
/// The units of a Zen 2 processor: 1 / 65536 of a joule.
const ZEN: u64 = 0xA1003;

#[test]
fn the_power_is_the_energy_of_the_time_between() {
    let mut meter = EnergyMeter::new(ZEN).unwrap();
    assert!(meter.is_due(5));
    assert_eq!(meter.read(1000, 5), None);
    assert!(!meter.is_due(SECOND) && meter.is_due(SECOND + 5));
    assert_eq!(meter.read(1000 + 42 * 65536, SECOND + 5), Some(42_000));
    assert_eq!(meter.read(1000 + 42 * 65536 + 65536 * 45, 3 * SECOND + 5), Some(22_500));
    assert_eq!(meter.read(1000 + 42 * 65536 + 65536 * 45, 4 * SECOND + 5), Some(0));
}

#[test]
fn the_register_can_pass_its_end_once() {
    let mut meter = EnergyMeter::new(ZEN).unwrap();
    meter.read(u32::MAX - 65535, SECOND);
    assert_eq!(meter.read(65536 * 9, 2 * SECOND), Some(10_000));
}

#[test]
fn a_pause_gives_no_number() {
    let mut meter = EnergyMeter::new(ZEN).unwrap();
    meter.read(0, SECOND);
    assert_eq!(meter.read(65536 * 100, 400 * SECOND), None);
    assert_eq!(meter.read(65536 * 130, 401 * SECOND), Some(30_000));
    // The clock never goes back. A wrong value must not stop the desktop.
    assert_eq!(meter.read(0, 5), None);
}

#[test]
fn a_register_without_a_unit_is_no_meter() {
    assert!(EnergyMeter::new(0).is_none() && EnergyMeter::new(0xF00FF).is_none());
}
