use cranos_boot_info::slots::{DRIVER_CLASSES, FirmwareExit};

fn text(exit: &FirmwareExit) -> String {
    let mut out = String::new();
    exit.write(&mut out, 1_000_000).unwrap();
    out
}

#[test]
fn the_end_of_the_firmware_names_its_calls_and_the_stopped_drivers() {
    let mut exit = FirmwareExit::begin();
    assert!(exit.get().is_none(), "the firmware still runs");
    exit.call(112_600);
    assert_eq!(text(&exit.get().unwrap()), "calls=1 us=112600");

    // The firmware can refuse more calls than the record has places.
    (0..5).for_each(|n| exit.call(n));
    assert_eq!(text(&exit), "calls=6 us=112600,0,1,2");

    let usb = DRIVER_CLASSES.iter().position(|(name, ..)| *name == "USB").unwrap();
    let mut exit = FirmwareExit::begin();
    exit.stop(usb, 30_000);
    exit.stop(usb, 10_000);
    exit.call(5);
    assert_eq!(text(&exit), "calls=1 us=5 USB=2:40000");
    assert!(FirmwareExit::NONE.get().is_none());
}
