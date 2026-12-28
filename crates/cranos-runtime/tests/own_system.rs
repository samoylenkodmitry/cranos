use std::fs;
use std::path::{Path, PathBuf};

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

const LEFT: [(&str, &str); 5] = [
    // This folder is inside the image with the graphics driver.
    ("cranos-kernel/src/ring0.rs", "usr/lib/firmware/nvidia"),
    // Until the image with the graphics driver has its own kernel (steps B and C).
    (
        "cranos-kernel/src/svm/services.rs",
        "vol0:/boot/vmlinuz-linux-lts",
    ),
    // Until CranOS brings the firmware of the Wi-Fi card, the names of devices and the shaders (step D).
    ("cranos-kernel/src/wifi/firmware.rs", "/lib/firmware"),
    ("cranos-kernel/src/hwids.rs", "/usr/share/"),
    (
        "cranos-kernel/src/wgpu_custom/shader_pack.rs",
        "vol0:/boot/cranpose_sm75_pack.crnp",
    ),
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
    ] {
        assert_eq!(places(line).len(), 1, "{line}");
    }
    for line in [
        r##"let script = "#!/usr/bin/bash\necho""##,
        r#"path_base == "/boot/slots""#,
        r#"open("vol0:/cranos/gpu-service.img")"#,
        "a / b /usr/ c",
    ] {
        assert!(places(line).is_empty(), "{line}");
    }
}
