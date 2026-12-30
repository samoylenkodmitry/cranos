use std::fs;
use std::path::{Path, PathBuf};

use cranos_runtime::time_zone::DateTime;
use cranos_runtime::unix_clock::{UnixClock, hardware_time};

const SECOND: u64 = 1_000_000_000;
const NIGHT: i64 = 1_798_079_879;

#[test]
fn the_clock_goes_on_from_its_last_time() {
    let clock = UnixClock::new();
    assert_eq!(
        (
            clock.now(5 * SECOND),
            clock.now_ns(5 * SECOND),
            clock.at_boot()
        ),
        (None, None, None)
    );
    clock.set(NIGHT * SECOND as i64 + 700_000_000, 5 * SECOND);
    assert_eq!(clock.now(5 * SECOND), Some(NIGHT));
    assert_eq!(clock.now(5 * SECOND + 300_000_000), Some(NIGHT + 1));
    // A core can read a moment before the one that set the clock.
    assert_eq!(clock.now(4 * SECOND), Some(NIGHT - 1));
    clock.set((NIGHT - 86_400) * SECOND as i64, 6 * SECOND);
    assert_eq!(clock.now(7 * SECOND), Some(NIGHT - 86_399));
}

#[test]
fn the_hardware_clock_moves_the_time_only_by_whole_seconds() {
    let clock = UnixClock::new();
    assert!(clock.follow(NIGHT, SECOND));
    // The rate of the processor and the one of the hardware clock differ a little.
    assert!(!clock.follow(NIGHT + 601, 601 * SECOND));
    assert!(!clock.follow(NIGHT + 599, 601 * SECOND));
    assert_eq!(clock.now(601 * SECOND), Some(NIGHT + 600));
    assert!(clock.follow(NIGHT + 602, 601 * SECOND));
    assert_eq!(clock.now(601 * SECOND), Some(NIGHT + 602));
}

#[test]
fn the_registers_give_one_time_in_each_mode() {
    let night = Some(NIGHT);
    // 24 hours in BCD, 24 hours in binary, 12 hours in BCD, 12 hours in binary.
    assert_eq!(
        hardware_time([0x59, 0x37, 0x02, 0x24, 0x12, 0x26, 0x02]),
        night
    );
    assert_eq!(hardware_time([59, 37, 2, 24, 12, 26, 0x06]), night);
    assert_eq!(
        hardware_time([0x59, 0x37, 0x02, 0x24, 0x12, 0x26, 0x00]),
        night
    );
    assert_eq!(
        hardware_time([59, 37, 0x82, 24, 12, 26, 0x04]),
        night.map(|at| at + 12 * 3600)
    );
    // Midnight and noon are 12 in a clock with 12 hours.
    let day = NIGHT - NIGHT % 86_400;
    assert_eq!(
        hardware_time([0, 0, 0x12, 0x24, 0x12, 0x26, 0x00]),
        Some(day)
    );
    assert_eq!(
        hardware_time([0, 0, 0x92, 0x24, 0x12, 0x26, 0x00]),
        Some(day + 12 * 3600)
    );
}

#[test]
fn a_clock_without_power_gives_no_time() {
    for registers in [
        [0xFF; 7],
        [0; 7],
        [0, 0, 0, 0x31, 0x02, 0x26, 0x02],
        [0, 0, 0, 0x29, 0x02, 0x26, 0x02],
        [0, 0, 0x24, 0x01, 0x01, 0x26, 0x02],
        [0, 0x60, 0, 0x01, 0x01, 0x26, 0x02],
        [0x0A, 0, 0, 0x01, 0x01, 0x26, 0x02],
        [0, 0, 0, 0x01, 0x13, 0x26, 0x02],
        [0, 0, 0x13, 0x01, 0x01, 0x26, 0x00],
    ] {
        assert_eq!(hardware_time(registers), None, "{registers:02x?}");
    }
    assert!(hardware_time([0, 0, 0, 0x29, 0x02, 0x28, 0x02]).is_some());
}

#[test]
fn a_date_and_its_unix_time_belong_together() {
    for at in [
        0,
        -1,
        NIGHT,
        951_782_400,
        1_709_164_800,
        1_735_689_599,
        4_102_444_799,
    ] {
        assert_eq!(DateTime::from_unix(at).to_unix(), at);
    }
}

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

fn uses_of_the_hardware_clock(text: &str) -> Vec<&str> {
    let is_port = |word: &str| {
        let digits = word
            .trim()
            .trim_end_matches("u16")
            .replace('_', "")
            .to_lowercase();
        let number = digits.strip_prefix("0x").map_or_else(
            || digits.parse().ok(),
            |hex| u32::from_str_radix(hex, 16).ok(),
        );
        number.is_some_and(|port| (0x70..=0x77).contains(&port))
    };
    let first_argument = |line: &str, call: &str| {
        line.match_indices(call).any(|(at, _)| {
            line[at + call.len()..]
                .split([',', ')'])
                .next()
                .is_some_and(is_port)
        })
    };
    text.lines()
        .filter(|line| {
            let line = line.split("//").next().unwrap_or_default();
            ["inb(", "outb(", "inl(", "outl(", "inw(", "outw("]
                .iter()
                .any(|call| first_argument(line, call))
                || line
                    .split(": u16 =")
                    .nth(1)
                    .is_some_and(|value| is_port(value.trim_end_matches(';')))
                || line.contains("hardware_clock::")
                || line.contains("get_time(")
        })
        .collect()
}

#[test]
fn only_one_module_reads_the_hardware_clock() {
    let crates = Path::new(env!("CARGO_MANIFEST_DIR")).parent().unwrap();
    let mut files = Vec::new();
    for name in ["cranos-kernel", "cranos-boot", "cranos-user"] {
        sources(&crates.join(name).join("src"), &mut files);
    }
    assert!(files.len() > 100, "{}", files.len());
    let mut readers = Vec::new();
    for file in files {
        let text = fs::read_to_string(&file).unwrap();
        let name = file
            .strip_prefix(crates)
            .unwrap()
            .to_str()
            .unwrap()
            .to_owned();
        for line in uses_of_the_hardware_clock(&text) {
            if !matches!(
                name.as_str(),
                "cranos-kernel/src/local_time/clock.rs"
                    | "cranos-kernel/src/local_time/hardware_clock.rs"
            ) {
                readers.push(format!("{name}: {}", line.trim()));
            }
            // Another system on this computer can use the clock, so CranOS never sets it.
            assert!(
                !line.contains("0x71,"),
                "{name} writes the hardware clock: {line}"
            );
        }
    }
    assert!(
        readers.is_empty(),
        "use local_time::unix_now() here:\n{}",
        readers.join("\n")
    );
}

#[test]
fn the_search_finds_a_reader() {
    for line in [
        "        outb(0x70, reg | 0x80);",
        "let v = unsafe { crate::serial::inb(0x71) };",
        "inb(0x0071)",
        "outb(112, 0)",
        "const CMOS: u16 = 0x70;",
        "crate::local_time::hardware_clock::read()",
        "uefi::runtime::get_time()",
    ] {
        assert_eq!(uses_of_the_hardware_clock(line).len(), 1, "{line}");
    }
    for line in [
        "0x071 => u64::from(1),",
        "w32(mmio, 0x70, val);",
        "const STATUS: u64 = 0x70;",
        "inb(0x60)",
        "// outb(0x70, 1)",
    ] {
        assert!(uses_of_the_hardware_clock(line).is_empty(), "{line}");
    }
}
