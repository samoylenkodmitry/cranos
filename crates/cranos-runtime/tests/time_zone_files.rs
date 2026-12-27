//! Compares the built-in zones with the zone files and the C library of this computer.
//!
//! The file has one test, because it changes the variable TZ of the process.
#![cfg(unix)]

use std::ffi::{c_char, c_int, c_long};
use std::fs;
use std::path::Path;
use std::process::Command;

use cranos_runtime::time_zone::Zone;

#[repr(C)]
struct Tm {
    fields: [c_int; 9],
    offset: c_long,
    name: *const c_char,
}

unsafe extern "C" {
    fn localtime_r(at: *const i64, out: *mut Tm) -> *mut Tm;
    fn tzset();
}

fn use_zone(value: &str) {
    // The process has one thread that reads the variable.
    unsafe {
        std::env::set_var("TZ", value);
        tzset();
    }
}

fn library_offset(at: i64) -> i32 {
    let mut out = Tm {
        fields: [0; 9],
        offset: 0,
        name: std::ptr::null(),
    };
    assert!(!unsafe { localtime_r(&at, &mut out) }.is_null());
    out.offset as i32
}

/// First moment from January 2026 to 2035 at which the C library and the table differ.
///
/// The Palestinian zones have changes in the month of Ramadan that no rule holds. From 2036 they
/// fall into the summer, so the comparison ends before. Morocco had such a change until March 2026.
/// The table has one earlier rule for a zone. Cuba had two in 2026, the older one until March.
fn difference(zone: Zone) -> Option<(i64, i32, i32)> {
    const YEAR_2026: i64 = 1_767_225_600;
    const APRIL_2026: i64 = 1_775_001_600;
    let later = ["Africa/Casablanca", "Africa/El_Aaiun", "America/Havana"].contains(&zone.name());
    let start = if later { APRIL_2026 } else { YEAR_2026 };
    const END: i64 = 2_082_758_400;
    const STEP: i64 = 43_200;
    let check = |at| {
        let (library, own) = (library_offset(at), zone.offset(at));
        (library != own).then_some((at, library, own))
    };
    let mut before = library_offset(start);
    for at in (start..END).step_by(STEP as usize) {
        let now = library_offset(at);
        if now != before {
            // Find the second of the change and look at both sides of it.
            let (mut low, mut high) = (at - STEP, at);
            while high - low > 1 {
                let middle = (low + high) / 2;
                if library_offset(middle) == before {
                    low = middle
                } else {
                    high = middle
                }
            }
            if let Some(found) = check(low).or_else(|| check(high)) {
                return Some(found);
            }
            before = now;
        }
        let own = zone.offset(at);
        if now != own {
            return Some((at, now, own));
        }
    }
    None
}

#[test]
fn the_table_agrees_with_this_computer() {
    // The library reads the file that a guest gets. The start script of the guest writes it.
    let folder = std::env::temp_dir().join(format!("cranos-zones-{}", std::process::id()));
    fs::create_dir_all(&folder).unwrap();
    // Alternate between two file paths so tzset always reloads the file while avoiding 450 inode creates.
    let paths = [folder.join("zone-a"), folder.join("zone-b")];
    let tz_specs = [
        format!(":{}", paths[0].display()),
        format!(":{}", paths[1].display()),
    ];
    for (idx, zone) in Zone::all().enumerate() {
        let bytes = zone.file();
        // The C library of macOS does not read a rule with a negative hour.
        if cfg!(target_os = "macos") && bytes.windows(2).any(|pair| pair == b"/-") {
            continue;
        }
        let slot = idx & 1;
        fs::write(&paths[slot], &bytes).unwrap();
        use_zone(&tz_specs[slot]);
        assert_eq!(difference(zone), None, "file of {}", zone.name());
    }
    // The start script writes the same file. A folder that takes no file must not stop the guest.
    let zone = Zone::find("America/Argentina/Salta").unwrap();
    let script = "#!/usr/bin/bash\nprintf '%s %s' \"${TZDIR-none}\" \"${TZ-none}\"\n";
    assert_eq!(Zone::UTC.guest_script(script.into()), script);
    let run = |root: &Path| {
        let script = zone
            .guest_script(script.into())
            .replace("/etc/zoneinfo", root.to_str().unwrap());
        assert!(script.starts_with("#!/usr/bin/bash\nif "), "{script}");
        let run = Command::new("bash")
            .args(["-euc", &script])
            .env_remove("TZ")
            .output()
            .unwrap();
        assert!(run.status.success(), "{run:?}");
        String::from_utf8(run.stdout).unwrap()
    };
    let root = folder.join("etc/zoneinfo");
    assert_eq!(run(&root), format!("{} {}", root.display(), zone.name()));
    assert_eq!(fs::read(root.join(zone.name())).unwrap(), zone.file());
    fs::write(folder.join("full"), "").unwrap();
    assert_eq!(run(&folder.join("full")), "none none");
    fs::remove_dir_all(&folder).unwrap();

    let files = Path::new("/usr/share/zoneinfo");
    let Ok(data) = fs::read_to_string(files.join("tzdata.zi")) else {
        eprintln!("this computer has no zone data to compare");
        return;
    };
    // Each release of the zone data can change some countries. Another release than the one of the
    // table proves only that the most zones agree.
    let release = |text: &str| {
        text.split_whitespace()
            .find(|word| word.starts_with("20"))
            .map(|word| word[..5].to_string())
    };
    let table = include_str!("../src/time_zones.txt");
    let (here, own) = (
        release(data.lines().next().unwrap()),
        release(table.lines().next().unwrap()),
    );
    let mut differ = Vec::new();
    let mut compared = 0;
    for zone in Zone::all().filter(|zone| files.join(zone.name()).is_file()) {
        use_zone(zone.name());
        compared += 1;
        if let Some(found) = difference(zone) {
            differ.push((zone.name(), found));
        }
    }
    eprintln!(
        "compared {compared} zones, table {own:?}, this computer {here:?}, different: {differ:?}"
    );
    assert!(compared > 400, "{compared}");
    let allowed = if here == own { 0 } else { compared / 20 };
    assert!(differ.len() <= allowed, "{differ:?}");
}
