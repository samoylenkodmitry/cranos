use cranos_runtime::volume_path::volume_kind;

#[test]
fn only_the_whole_first_part_names_a_volume() {
    for (path, kind) in [
        ("/data", Some("data")),
        ("/data0/", Some("data")),
        ("/esp0/EFI/CRANOS", Some("esp")),
        ("/esp", Some("esp")),
        ("/ram", Some("ram")),
        ("/ram/notes.txt", Some("ram")),
        ("/ntfs12/Users", Some("ntfs")),
        ("/exfat0/a", Some("exfat")),
        ("/iso1/boot", Some("iso")),
        ("/usb12/Photos", Some("usb")),
        ("/usbstick", None),
        ("/database/data0", None),
        ("/ramdisk", None),
        ("/espresso/esp0", None),
        ("/isolinux", None),
        ("/home/data", None),
        ("vol0:/data", None),
        ("data0/a", None),
        ("/", None),
        ("", None),
    ] {
        assert_eq!(volume_kind(path), kind, "{path}");
    }
}
