use cranos_runtime::guest_kernel::{MAX_COMMAND_LINE, OWN, command_line};

#[test]
fn a_container_finds_its_devices_in_the_order_of_the_start_program() {
    let line = command_line(OWN, "console=ttyS0 quiet").unwrap();
    let devices: Vec<&str> = line.split(' ').filter_map(|word| word.strip_prefix("virtio_mmio.device=")).collect();
    // The same start program loads the driver as a module in a guest with another kernel.
    let start = include_str!("../../../scripts/cranos_builder_init.c");
    let start = start.split("(long)\"").find(|text| text.starts_with("device=")).unwrap();
    let modules: Vec<&str> =
        start.split('"').next().unwrap().split(' ').map(|word| word.strip_prefix("device=").unwrap()).collect();
    assert_eq!(devices, modules);
    assert_eq!(devices.len(), 7);
    assert!(line.starts_with("console=ttyS0 quiet ") && !line.contains("  "));
}

#[test]
fn a_line_with_devices_and_the_line_of_another_kernel_stay_as_they_are() {
    let own = "quiet virtio_mmio.device=4K@0xd0008000:3";
    assert_eq!(command_line(OWN, own).unwrap(), own);
    assert_eq!(command_line("vol0:/other/bzImage", "quiet").unwrap(), "quiet");
}

#[test]
fn the_words_for_the_first_program_stay_at_the_end() {
    let line = command_line(OWN, "quiet rdinit=/tools/first -- --one --two").unwrap();
    assert!(line.starts_with("quiet rdinit=/tools/first virtio_mmio.device=4K@0xd0001000:5 "), "{line}");
    assert!(line.ends_with("0xd0007000:3 -- --one --two"), "{line}");
}

#[test]
fn a_line_without_room_for_each_device_is_an_error() {
    let devices = command_line(OWN, "").unwrap().len();
    let longest = "x".repeat(MAX_COMMAND_LINE - devices);
    assert_eq!(command_line(OWN, &longest).unwrap().len(), MAX_COMMAND_LINE);
    assert!(command_line(OWN, &format!("{longest}x")).unwrap_err().contains("1024"));
}
