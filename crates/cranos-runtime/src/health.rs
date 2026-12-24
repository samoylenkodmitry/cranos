//! What the page Diagnostics says about each part of the computer, in words of a person.
//!
//! The source is the list of findings at the start of the hardware report. Each finding has the
//! form `[OK]`, `[WARN]` or `[CRITICAL]` and a text for a technician. An unknown finding keeps its
//! own text, so no fault gets lost.

use alloc::format;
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

/// The parts of the computer, the worst state first. Two findings about one part give one line.
pub fn parts(report: &str) -> Vec<Part> {
    let mut parts: Vec<Part> = Vec::new();
    for (state, finding) in report.lines().filter_map(finding) {
        let Some((name, text)) = plain(state, finding) else { continue };
        match parts.iter_mut().find(|part| part.name == name) {
            Some(part) if part.state == state => {
                part.text.push(' ');
                part.text.push_str(&text);
            }
            Some(part) if part.state > state => {}
            Some(part) => *part = Part { name, state, text },
            None => parts.push(Part { name, state, text }),
        }
    }
    parts.sort_by(|a, b| b.state.cmp(&a.state));
    parts
}

fn finding(line: &str) -> Option<(State, &str)> {
    [("[OK] ", State::Good), ("[WARN] ", State::Warning), ("[CRITICAL] ", State::Problem)]
        .into_iter()
        .find_map(|(mark, state)| Some((state, line.trim_start().strip_prefix(mark)?.trim())))
}

/// Name of the part and the text for a person. `None` leaves the finding to the report.
fn plain(state: State, finding: &str) -> Option<(String, String)> {
    let good = state == State::Good;
    let say = |name: &str, text: &str| Some((String::from(name), String::from(text)));
    if finding.starts_with("nvme") {
        let model = finding.split('\'').nth(1).unwrap_or("").trim();
        let name = if model.is_empty() { String::from("Disk") } else { format!("Disk {model}") };
        return Some((name, disk(state, finding)));
    }
    if finding.starts_with("Processor clock: ") {
        return if good { None } else { say(PROCESSOR, "No second timer checked its clock. The time of day can drift.") };
    }
    if finding.starts_with("Volumes:") {
        return None;
    }
    if finding.starts_with("CPU MCA") {
        return match state {
            State::Good => say(PROCESSOR, "No errors."),
            State::Warning => say(PROCESSOR, "It had errors and corrected them."),
            State::Problem => say(PROCESSOR, "It had errors that it could not correct."),
        };
    }
    let slower = " It is hot, so it runs slower. Look at the fans and remove the dust.";
    let hot = " This is too hot. Look at the fans and remove the dust.";
    for (prefix, name, advice) in [("CPU t", PROCESSOR, slower), ("GPU t", GRAPHICS, hot)] {
        if finding.starts_with(prefix) {
            let degrees = finding.split(' ').find_map(|word| word.parse::<i32>().ok())?;
            let advice = if good { "" } else { advice };
            return Some((String::from(name), format!("{degrees} °C.{advice}")));
        }
    }
    if finding.starts_with("PCIe") {
        return if good {
            say("Connections Inside", "No errors.")
        } else {
            say("Connections Inside", "A part has a slow connection or had errors. Details names it.")
        };
    }
    if finding.starts_with("ACPI") {
        return if good {
            say("Firmware", "No errors.")
        } else {
            say("Firmware", "A table of the firmware has an error. An update from the maker of the computer can help.")
        };
    }
    if finding.contains("AIR-GAP") {
        return say(NETWORK, "Off, because the air gap is on.");
    }
    if finding.starts_with("No active bare-metal Ethernet NIC") {
        return say(NETWORK, "CranOS found no network card that it can use.");
    }
    if let Some(network) = finding.strip_prefix("Network: ") {
        return if network.contains("link DOWN") || network == "offline" {
            say(NETWORK, "Not connected.")
        } else if network.contains("no DHCP") {
            say(NETWORK, "Connected, but it has no address yet.")
        } else {
            say(NETWORK, "Connected.")
        };
    }
    say("Other", finding)
}

fn disk(state: State, finding: &str) -> String {
    let number = |key: &str| -> Option<i64> {
        let rest = finding.split_once(key)?.1;
        rest.split(|c: char| c != '-' && !c.is_ascii_digit()).next()?.parse().ok()
    };
    let temperature = number("temp=");
    match state {
        State::Good => temperature.map_or_else(|| "No errors.".into(), |t| format!("No errors. {t} °C.")),
        State::Warning => {
            let hot = temperature.filter(|&t| t >= 70);
            let worn = number("wear=").filter(|&wear| wear >= 80);
            match (hot, worn, number("err_log=")) {
                (Some(t), ..) => format!("{t} °C. This is hot for a disk. Give it more air."),
                (_, Some(wear), _) => format!("{wear} % of its life is over. Plan a new disk."),
                (.., Some(count)) => format!("It refused {count} commands. No file is damaged."),
                _ => "It gives no report about its health.".into(),
            }
        }
        State::Problem if finding.contains("state=") => "It does not answer. Restart the computer. If it stays, look at its connection.".into(),
        // The disk counts these errors for its whole life, so the number alone does not say when they came.
        State::Problem => match number("media_err=").filter(|&count| count > 0 && finding.contains("crit=0x0 ")) {
            Some(count) => format!("Errors in stored data since it was new: {count}. Keep a copy of your files on another disk."),
            None => "It has a fault. Copy your files to another disk soon.".into(),
        },
    }
}
