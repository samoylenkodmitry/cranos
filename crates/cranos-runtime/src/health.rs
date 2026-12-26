#![forbid(unsafe_code)]
//! What the page Diagnostics says about each part of the computer, in words of a person.
//!
//! The source is the list of findings at the start of the hardware report. Each finding has the
//! form `[OK]`, `[WARN]` or `[CRITICAL]` and a text for a technician. An unknown finding keeps its
//! own text, so no fault gets lost.

use alloc::string::String;
use alloc::vec::Vec;

#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum State {
    Good,
    Warning,
    Problem,
}

/// One line of the page.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Part {
    pub name: String,
    pub state: State,
    pub text: String,
}

const PROCESSOR: &str = "Processor";
const GRAPHICS: &str = "Graphics Card";
const NETWORK: &str = "Network";

#[derive(Clone, Copy)]
enum PartName<'a> {
    Static(&'static str),
    Disk(&'a str),
}

impl PartName<'_> {
    fn matches(self, existing: &str) -> bool {
        match self {
            Self::Static(s) => existing == s,
            Self::Disk("") => existing == "Disk",
            Self::Disk(model) => existing.strip_prefix("Disk ") == Some(model),
        }
    }

    fn write_to(self, out: &mut String) {
        match self {
            Self::Static(s) => out.push_str(s),
            Self::Disk("") => out.push_str("Disk"),
            Self::Disk(model) => {
                out.push_str("Disk ");
                out.push_str(model);
            }
        }
    }
}

#[derive(Clone, Copy)]
enum PlainKind<'a> {
    Disk,
    ClockUnchecked,
    Mca(State),
    Thermal { degrees: i32, advice: &'static str },
    Connections(bool),
    Firmware(bool),
    NetworkStatic(&'static str),
    Raw(&'a str),
}

/// Parses `report` into `out` reusing any previously allocated `Part` strings, keeping the worst
/// state first. Two findings about one part give one line.
pub fn parts_into(report: &str, out: &mut Vec<Part>) {
    let mut count = 0usize;
    for line in report.lines() {
        let Some((state, item)) = finding(line) else {
            continue;
        };
        let Some((part_name, kind)) = classify(state, item) else {
            continue;
        };
        if let Some(pos) = out[..count]
            .iter()
            .position(|part| part_name.matches(&part.name))
        {
            if out[pos].state == state {
                out[pos].text.push(' ');
                write_plain_text(kind, state, item, &mut out[pos].text);
            } else if out[pos].state < state {
                out[pos].state = state;
                out[pos].text.clear();
                write_plain_text(kind, state, item, &mut out[pos].text);
            }
        } else if let Some(slot) = out.get_mut(count) {
            slot.name.clear();
            part_name.write_to(&mut slot.name);
            slot.state = state;
            slot.text.clear();
            write_plain_text(kind, state, item, &mut slot.text);
            count += 1;
        } else {
            let mut name = String::new();
            part_name.write_to(&mut name);
            let mut text = String::new();
            write_plain_text(kind, state, item, &mut text);
            out.push(Part { name, state, text });
            count += 1;
        }
    }
    out.truncate(count);
    out.sort_by_key(|a| core::cmp::Reverse(a.state));
}

/// The parts of the computer, the worst state first. Two findings about one part give one line.
pub fn parts(report: &str) -> Vec<Part> {
    let mut out = Vec::new();
    parts_into(report, &mut out);
    out
}

fn finding(line: &str) -> Option<(State, &str)> {
    let trimmed = line.trim_start();
    if let Some(rest) = trimmed.strip_prefix("[OK] ") {
        Some((State::Good, rest.trim()))
    } else if let Some(rest) = trimmed.strip_prefix("[WARN] ") {
        Some((State::Warning, rest.trim()))
    } else if let Some(rest) = trimmed.strip_prefix("[CRITICAL] ") {
        Some((State::Problem, rest.trim()))
    } else {
        None
    }
}

fn classify<'a>(state: State, item: &'a str) -> Option<(PartName<'a>, PlainKind<'a>)> {
    let good = state == State::Good;
    if item.starts_with("nvme") {
        let model = item.split('\'').nth(1).unwrap_or("").trim();
        return Some((PartName::Disk(model), PlainKind::Disk));
    }
    if item.starts_with("Processor clock: ") {
        return if good {
            None
        } else {
            Some((PartName::Static(PROCESSOR), PlainKind::ClockUnchecked))
        };
    }
    if item.starts_with("Volumes:") {
        return None;
    }
    if item.starts_with("CPU MCA") {
        return Some((PartName::Static(PROCESSOR), PlainKind::Mca(state)));
    }
    let slower = " It is hot, so it runs slower. Look at the fans and remove the dust.";
    let hot = " This is too hot. Look at the fans and remove the dust.";
    for (prefix, name, advice) in [("CPU t", PROCESSOR, slower), ("GPU t", GRAPHICS, hot)] {
        if item.starts_with(prefix) {
            let degrees = item.split(' ').find_map(|word| word.parse::<i32>().ok())?;
            let advice = if good { "" } else { advice };
            return Some((
                PartName::Static(name),
                PlainKind::Thermal { degrees, advice },
            ));
        }
    }
    if item.starts_with("PCIe") {
        return Some((
            PartName::Static("Connections Inside"),
            PlainKind::Connections(good),
        ));
    }
    if item.starts_with("ACPI") {
        return Some((PartName::Static("Firmware"), PlainKind::Firmware(good)));
    }
    if item.contains("AIR-GAP") {
        return Some((
            PartName::Static(NETWORK),
            PlainKind::NetworkStatic("Off, because the air gap is on."),
        ));
    }
    if item.starts_with("No active bare-metal Ethernet NIC") {
        return Some((
            PartName::Static(NETWORK),
            PlainKind::NetworkStatic("CranOS found no network card that it can use."),
        ));
    }
    if let Some(network) = item.strip_prefix("Network: ") {
        let text = if network.contains("link DOWN") || network == "offline" {
            "Not connected."
        } else if network.contains("no DHCP") {
            "Connected, but it has no address yet."
        } else {
            "Connected."
        };
        return Some((PartName::Static(NETWORK), PlainKind::NetworkStatic(text)));
    }
    Some((PartName::Static("Other"), PlainKind::Raw(item)))
}

fn write_plain_text(kind: PlainKind<'_>, state: State, item: &str, out: &mut String) {
    match kind {
        PlainKind::Disk => write_disk_text(state, item, out),
        PlainKind::ClockUnchecked => {
            out.push_str("No second timer checked its clock. The time of day can drift.");
        }
        PlainKind::Mca(s) => out.push_str(match s {
            State::Good => "No errors.",
            State::Warning => "It had errors and corrected them.",
            State::Problem => "It had errors that it could not correct.",
        }),
        PlainKind::Thermal { degrees, advice } => {
            push_i64(out, i64::from(degrees));
            out.push_str(" °C.");
            out.push_str(advice);
        }
        PlainKind::Connections(true) | PlainKind::Firmware(true) => out.push_str("No errors."),
        PlainKind::Connections(false) => {
            out.push_str("A part has a slow connection or had errors. Details names it.");
        }
        PlainKind::Firmware(false) => {
            out.push_str(
                "A table of the firmware has an error. An update from the maker of the computer can help.",
            );
        }
        PlainKind::NetworkStatic(s) => out.push_str(s),
        PlainKind::Raw(s) => out.push_str(s),
    }
}

fn write_disk_text(state: State, item: &str, out: &mut String) {
    let number = |key: &str| -> Option<i64> {
        let rest = item.split_once(key)?.1;
        rest.split(|c: char| c != '-' && !c.is_ascii_digit())
            .next()?
            .parse()
            .ok()
    };
    let temperature = number("temp=");
    match state {
        State::Good => match temperature {
            Some(t) => {
                out.push_str("No errors. ");
                push_i64(out, t);
                out.push_str(" °C.");
            }
            None => out.push_str("No errors."),
        },
        State::Warning => {
            let hot = temperature.filter(|&t| t >= 70);
            let worn = number("wear=").filter(|&wear| wear >= 80);
            match (hot, worn, number("err_log=")) {
                (Some(t), ..) => {
                    push_i64(out, t);
                    out.push_str(" °C. This is hot for a disk. Give it more air.");
                }
                (_, Some(wear), _) => {
                    push_i64(out, wear);
                    out.push_str(" % of its life is over. Plan a new disk.");
                }
                (.., Some(count)) => {
                    out.push_str("It refused ");
                    push_i64(out, count);
                    out.push_str(" commands. No file is damaged.");
                }
                _ => out.push_str("It gives no report about its health."),
            }
        }
        State::Problem if item.contains("state=") => {
            out.push_str(
                "It does not answer. Restart the computer. If it stays, look at its connection.",
            );
        }
        // The disk counts these errors for its whole life, so the number alone does not say when they came.
        State::Problem => {
            match number("media_err=").filter(|&count| count > 0 && item.contains("crit=0x0 ")) {
                Some(count) => {
                    out.push_str("Errors in stored data since it was new: ");
                    push_i64(out, count);
                    out.push_str(". Keep a copy of your files on another disk.");
                }
                None => out.push_str("It has a fault. Copy your files to another disk soon."),
            }
        }
    }
}

fn push_i64(out: &mut String, v: i64) {
    if v < 0 {
        out.push('-');
    }
    let mut n = v.unsigned_abs();
    let mut buf = [0u8; 20];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}
