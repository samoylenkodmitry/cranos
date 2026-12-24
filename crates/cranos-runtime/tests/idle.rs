use cranos_runtime::idle::{Idle, IdleConfig};
use cranos_runtime::system_config::SystemConfig;

const MINUTE: u64 = 60_000_000_000;

fn after(minutes: u8) -> IdleConfig {
    IdleConfig { display_minutes: Some(minutes), lock: true }
}

#[test]
fn turns_off_once_after_the_time_without_a_person() {
    let mut idle = Idle::new();
    idle.used(MINUTE);
    assert!(!idle.poll(6 * MINUTE - 1, after(5), false));
    assert!(idle.poll(6 * MINUTE, after(5), false) && idle.is_dark());
    assert!(!idle.poll(7 * MINUTE, after(5), false) && idle.is_dark());
    // The first key only turns the display on. The second one is for a program.
    assert!(idle.used(8 * MINUTE) && !idle.is_dark());
    assert!(!idle.used(8 * MINUTE + 1));
    assert!(!idle.poll(12 * MINUTE, after(5), false));
    assert!(idle.poll(14 * MINUTE, after(5), false));
}

#[test]
fn a_film_keeps_the_display_on() {
    let mut idle = Idle::new();
    for minute in 0..60 {
        assert!(!idle.poll(minute * MINUTE, after(2), true));
    }
    assert!(!idle.poll(60 * MINUTE, after(2), false));
    assert!(idle.poll(61 * MINUTE, after(2), false));
    // A short sound of a program does not turn it on again.
    assert!(!idle.poll(62 * MINUTE, after(2), true) && idle.is_dark());
}

#[test]
fn stays_on_without_the_setting() {
    let mut idle = Idle::new();
    assert!(!idle.poll(u64::MAX, IdleConfig::default(), false) && !idle.is_dark());
}

#[test]
fn the_settings_file_keeps_the_choice() {
    let usual = SystemConfig::default().encode().unwrap();
    assert!(!String::from_utf8_lossy(&usual[12..]).contains("idle."));
    let mut cfg = SystemConfig::default();
    cfg.set_idle(IdleConfig { display_minutes: Some(10), lock: false });
    let file = cfg.encode().unwrap();
    assert!(String::from_utf8_lossy(&file[12..]).contains("idle.display_min=10\nidle.lock=off\n"));
    assert_eq!(SystemConfig::decode(&file).unwrap(), cfg);
    cfg.set_idle(IdleConfig::default());
    assert_eq!(cfg.encode().unwrap(), usual);
}

#[test]
fn the_settings_file_keeps_the_switch_for_the_waiting_program() {
    let usual = SystemConfig::default().encode().unwrap();
    let mut cfg = SystemConfig::default();
    cfg.set_waiting_program(false);
    let file = cfg.encode().unwrap();
    assert!(String::from_utf8_lossy(&file[12..]).contains("programs.waiting=off\n"));
    assert_eq!(SystemConfig::decode(&file).unwrap(), cfg);
    cfg.set_waiting_program(true);
    assert_eq!(cfg.encode().unwrap(), usual);
}
