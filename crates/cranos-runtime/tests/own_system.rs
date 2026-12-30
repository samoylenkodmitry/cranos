use std::fs;
use std::path::{Path, PathBuf};

use cranos_runtime::kernel_io_drivers_hotpath::{CRANOS_WIFI_ESP_DIRS, CRANOS_WIFI_EXT4_DIRS};
use cranos_runtime::kernel_policy_sdk_arbiter_hotpath::{
    HWIDS_MEDIA_DIRS, PCI_IDS_ESP_PATHS, PCI_IDS_EXT4_PATHS, SHADER_PACK_AUTO_PATHS,
    USB_IDS_ESP_PATHS, USB_IDS_EXT4_PATHS,
};

const PLACES: [&str; 9] = [
    "/boot/",
    "vmlinuz",
    "initramfs",
    "/lib/modules",
    "/lib/firmware",
    "/usr/",
    "/lib64/",
    "/opt/",
    "/home/s",
];

const LEFT: [(&str, &str); 3] = [
    // This folder is inside the image with the graphics driver.
    ("cranos-kernel/src/ring0/gpu.rs", "usr/lib/firmware/nvidia"),
    // Until the image with the graphics driver has its own kernel (steps B and C).
    (
        "cranos-kernel/src/svm/services/boot_assets.rs",
        "vol0:/boot/vmlinuz-linux-lts",
    ),
    // CranOS searches `/cranos/firmware` and `/esp/EFI/cranos/firmware` first; this last-resort
    // fallback stays until deployed dual-boot machines mirror `iwlwifi-cc-a0-*.ucode[.zst]` into
    // CranOS storage (step D hardware transition).
    ("cranos-kernel/src/wifi/firmware/locate.rs", "/lib/firmware"),
];

fn sources(folder: &Path, found: &mut Vec<PathBuf>) {
    for entry in fs::read_dir(folder).unwrap() {
        let path = entry.unwrap().path();
        if path.is_dir() {
            sources(&path, found);
        } else if path.extension().is_some_and(|kind| kind == "rs") {
            found.push(path);
        }
    }
}

fn places(line: &str) -> Vec<String> {
    // Addresses of the HTTP server, and the first line of a script that runs in a container.
    let others = [
        "/boot/entries",
        "/boot/slots",
        "/boot/last_crash",
        "/boot/arm_b",
        "/boot/promote",
        "/boot/clear_b",
        "/boot/trace",
        "/boot/budget/compare",
        "/boot/budget",
        "/boot/zero_block",
        "/boot/warm-handoff/quiesce/selftest",
        "/boot/warm-handoff/quiesce",
        "/boot/warm-handoff/status",
        "/boot/warm-reboot",
        "#!/usr/bin/bash",
    ];
    let texts = line.split('"').skip(1).step_by(2);
    texts
        .map(|text| {
            others
                .iter()
                .fold(text.to_owned(), |text, other| text.replace(other, ""))
        })
        .filter(|text| PLACES.iter().any(|place| text.contains(place)))
        .collect()
}

#[test]
fn no_part_of_an_installed_linux_starts_a_program() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files = Vec::new();
    for name in ["cranos-kernel", "cranos-boot"] {
        sources(&crates.join(name).join("src"), &mut files);
    }
    assert!(files.len() > 100, "{}", files.len());
    let (mut bad, mut used) = (Vec::new(), [false; LEFT.len()]);
    for file in files {
        let name = file
            .strip_prefix(crates)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        let text = fs::read_to_string(&file).unwrap();
        for line in text
            .lines()
            .filter(|line| !line.trim_start().starts_with("//"))
        {
            for place in places(line) {
                match LEFT
                    .iter()
                    .position(|(owner, left)| *owner == name && place.contains(left))
                {
                    Some(at) => used[at] = true,
                    None => bad.push(format!("{name}: {}", line.trim())),
                }
            }
        }
    }
    assert!(
        bad.is_empty(),
        "take this from CranOS or from its folder `cranos`:\n{}",
        bad.join("\n")
    );
    assert_eq!(
        used,
        [true; LEFT.len()],
        "remove the entry of a reader that is gone"
    );
}

#[test]
fn the_search_finds_a_path_of_a_linux_system() {
    for line in [
        r#"const KERNEL: &str = "vol0:/boot/vmlinuz-linux-lts";"#,
        r#"let path = format!("/usr/lib/firmware/nvidia/{}", sub);"#,
        r#"OpenFile::open("vol1:/lib/modules/6.18/tun.ko")"#,
        r#".or_else(|_| read("vol0:/home/s/stage/CRANOSBL.CPO"))"#,
        r#"const IDS: &str = "/usr/share/hwdata/pci.ids";"#,
        r#"const USB: &str = "/usr/share/hwdata/usb.ids";"#,
        r#"const PACK: &str = "vol0:/boot/cranpose_sm75_pack.crnp";"#,
    ] {
        assert_eq!(places(line).len(), 1, "{line}");
    }
    for line in [
        r##"let script = "#!/usr/bin/bash\necho""##,
        r#"path_base == "/boot/slots""#,
        r#"open("vol0:/cranos/gpu-service.img")"#,
        r#"open("/cranos/hwdata/pci.ids")"#,
        r#"open("/esp/EFI/cranos/hwdata/usb.ids")"#,
        r#"open("/EFI/cranos/SHADERS.CRNP")"#,
        r#"open("vol0:/cranos/SHADERS.CRNP")"#,
        r#"open("/cranos/firmware/intel/iwlwifi")"#,
        r#"open("/esp/EFI/cranos/firmware/intel/iwlwifi")"#,
        "a / b /usr/ c",
    ] {
        assert!(places(line).is_empty(), "{line}");
    }
}

#[test]
fn cranos_asset_search_paths_are_self_contained_and_ordered() {
    for list in [
        PCI_IDS_EXT4_PATHS,
        PCI_IDS_ESP_PATHS,
        USB_IDS_EXT4_PATHS,
        USB_IDS_ESP_PATHS,
        HWIDS_MEDIA_DIRS,
        CRANOS_WIFI_EXT4_DIRS,
        CRANOS_WIFI_ESP_DIRS,
    ] {
        assert!(!list.is_empty());
        for &entry in list {
            let quoted = format!("\"{entry}\"");
            assert!(
                places(&quoted).is_empty(),
                "CranOS-owned search path must not reference host Linux: {entry}"
            );
        }
    }
    assert!(!SHADER_PACK_AUTO_PATHS.is_empty());
    assert_eq!(
        SHADER_PACK_AUTO_PATHS[0],
        ("esp", "/EFI/cranos/SHADERS.CRNP")
    );
    for &(src, path) in SHADER_PACK_AUTO_PATHS {
        assert!(matches!(src, "esp" | "ext4"), "unexpected source {src}");
        let quoted = format!("\"{path}\"");
        assert!(
            places(&quoted).is_empty(),
            "shader pack search path must not reference host Linux: {path}"
        );
    }
    assert_eq!(PCI_IDS_EXT4_PATHS[0], "/cranos/hwdata/pci.ids");
    assert_eq!(USB_IDS_EXT4_PATHS[0], "/cranos/hwdata/usb.ids");
    assert_eq!(CRANOS_WIFI_EXT4_DIRS[0], "/cranos/firmware/intel/iwlwifi");
    assert_eq!(
        CRANOS_WIFI_ESP_DIRS[0],
        "/esp/EFI/cranos/firmware/intel/iwlwifi"
    );
}
