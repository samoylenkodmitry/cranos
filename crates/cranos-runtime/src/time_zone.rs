//! Local time: time zones with their summer time, dates, and the text of the clock.
//!
//! The table `time_zones.txt` has the present rule of each zone, and the rule before it when a
//! country changed its law in 2026. A date before an older law can therefore be an hour off. The
//! hardware clock and all stored times stay in UTC.

use alloc::{format, string::String, vec, vec::Vec};

const TABLE: &str = include_str!("time_zones.txt");
/// First bytes of the zone in the memory page of a guest.
const GUEST_BLOCK_MARK: &[u8] = b"CRNZONE1";

/// Rules of the table with their zones.
fn table() -> impl Iterator<Item = (&'static str, &'static str)> {
    let other = |line: &&str| !["#", "until ", "link "].iter().any(|word| line.starts_with(word));
    TABLE.lines().filter(other).filter_map(|line| line.split_once(' '))
}

/// End and text of the rule that a zone had before its present rule.
fn until(name: &str) -> Option<(i64, &'static str)> {
    TABLE.lines().skip(1).map_while(|line| line.strip_prefix("until ")).find_map(|line| {
        let mut words = line.split(' ');
        let (end, rule) = (words.next()?.parse().ok()?, words.next()?);
        (words.next() == Some(name)).then_some((end, rule))
    })
}

/// Zone of the table, like `Asia/Tokyo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Zone {
    name: &'static str,
    rule: &'static str,
    until: Option<(i64, &'static str)>,
}

impl Zone {
    pub const UTC: Self = Self { name: "UTC", rule: "UTC0", until: None };

    pub fn all() -> impl Iterator<Item = Self> {
        table().flat_map(|(rule, names)| names.split(' ').map(move |name| Self { name, rule, until: until(name) }))
    }

    pub fn find(name: &str) -> Option<Self> {
        Self::all().find(|zone| zone.name == name)
    }

    /// Zone of a Linux system from the target of its link `/etc/localtime`. The name can be old.
    pub fn from_link(target: &str) -> Option<Self> {
        let (_, name) = target.split_once("/zoneinfo/")?;
        let name = name.strip_prefix("posix/").unwrap_or(name);
        Self::find(name).or_else(|| {
            let mut links = TABLE.lines().filter_map(|line| line.strip_prefix("link ")?.split_once(' '));
            Self::find(links.find(|(_, old)| old.split(' ').any(|old| old == name))?.0)
        })
    }

    pub const fn name(self) -> &'static str {
        self.name
    }

    /// Part of the name before the city, like `Asia`.
    pub fn region(self) -> &'static str {
        self.name.split('/').next().unwrap_or(self.name)
    }

    /// City for a list. A state or a country follows when the name has one.
    pub fn city(self) -> String {
        let mut parts = self.name.split('/').skip(1);
        match (parts.next(), parts.next()) {
            (Some(state), Some(city)) => format!("{city}, {state}"),
            (Some(city), None) => String::from(city),
            _ => String::from(self.name),
        }
        .replace('_', " ")
    }

    /// Seconds east of UTC at a Unix time.
    pub fn offset(self, unix: i64) -> i32 {
        let rule = self.until.filter(|(end, _)| unix < *end).map_or(self.rule, |(_, rule)| rule);
        Rule::parse(rule).map_or(0, |rule| rule.offset(unix))
    }

    /// Zone file for the C library and for programs that read `/etc/localtime`.
    ///
    /// The file has a change of the clock in the past. The C library uses the rule at the end of
    /// the file only after the last change. An earlier rule has its changes of ten years before
    /// it. Version 3 of the format allows a rule with a negative hour, as in Greenland.
    pub fn file(self) -> Vec<u8> {
        // The C library of macOS repeats the times of 400 years for a date before the first change.
        // The first change is therefore in 1970.
        let mut changes = vec![(0, 0)];
        let mut kinds = time_kinds(self.until.map_or(self.rule, |(_, rule)| rule));
        if let Some((end, rule)) = self.until {
            let last = DateTime::from_unix(end).year;
            let past = Rule::parse(rule).into_iter().flat_map(|rule| (last - 9..=last).filter_map(move |year| rule.changes(year)));
            changes.extend(past.flat_map(|(on, off)| [(on, 1), (off, 0)]).filter(|(at, _)| *at < end));
            changes.sort_unstable();
            let now = time_kinds(self.rule);
            changes.push((end, kinds.len() as u8));
            kinds.push(now[usize::from(self.offset(end) != now[0].0)]);
        }
        let names: String = kinds.iter().flat_map(|kind| [kind.1, "\0"]).collect();
        let mut file = Vec::new();
        for changes in [&[][..], &changes[..]] {
            file.extend_from_slice(b"TZif3");
            file.extend_from_slice(&[0; 15]);
            for count in [0, 0, 0, changes.len(), kinds.len(), names.len()] {
                file.extend_from_slice(&(count as u32).to_be_bytes());
            }
            changes.iter().for_each(|(at, _): &(i64, u8)| file.extend_from_slice(&at.to_be_bytes()));
            file.extend(changes.iter().map(|(_, kind)| kind));
            let mut name_at = 0;
            for (offset, name, summer) in &kinds {
                file.extend_from_slice(&offset.to_be_bytes());
                file.extend_from_slice(&[u8::from(*summer), name_at]);
                name_at += name.len() as u8 + 1;
            }
            file.extend_from_slice(names.as_bytes());
        }
        file.push(b'\n');
        file.extend_from_slice(self.rule.as_bytes());
        file.push(b'\n');
        file
    }

    /// Zone for a guest that starts from its saved memory. `cranos_snap_wait.c` reads it.
    ///
    /// The mark comes first, then the name in 64 bytes, the length of the zone file and the file.
    /// UTC has an empty name, because the saved memory can still have another zone.
    pub fn guest_block(self) -> Vec<u8> {
        let (name, file) = if self == Self::UTC { ("", Vec::new()) } else { (self.name, self.file()) };
        let mut block = GUEST_BLOCK_MARK.to_vec();
        block.extend_from_slice(name.as_bytes());
        block.resize(GUEST_BLOCK_MARK.len() + 64, 0);
        block.extend_from_slice(&(file.len() as u32).to_le_bytes());
        block.extend_from_slice(&file);
        block
    }

    /// Reads the name back from a block.
    pub fn from_guest_block(block: &[u8]) -> Option<Self> {
        let name = block.strip_prefix(GUEST_BLOCK_MARK)?.get(..64)?;
        let name = core::str::from_utf8(name.split(|byte| *byte == 0).next()?).ok()?;
        if name.is_empty() { Some(Self::UTC) } else { Self::find(name) }
    }

    /// Start script of a Linux guest with this zone. The new lines follow the first line.
    ///
    /// They write the zone file, because an image has only the zone UTC. They also name the zone:
    /// a program with its own data, like a browser, needs the name. A guest that cannot write the
    /// file keeps UTC.
    pub fn guest_script(self, script: String) -> String {
        let Some((shell, rest)) = script.split_once('\n').filter(|_| self != Self::UTC) else {
            return script;
        };
        let name = self.name;
        let folder = name.rsplit_once('/').map_or(String::new(), |(folder, _)| format!("/{folder}"));
        let bytes: String = self.file().iter().map(|byte| format!("\\{byte:03o}")).collect();
        format!(
            "{shell}\n\
             if mkdir -p /etc/zoneinfo{folder} && printf '{bytes}' >/etc/zoneinfo/{name}; then\n\
             export TZDIR=/etc/zoneinfo TZ={name}\nfi\n{rest}"
        )
    }
}

/// Moment of the year at which the clock changes, in local time before the change.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Change {
    month: u8,
    /// Number of the weekday in the month. The number 5 means the last one.
    week: u8,
    weekday: u8,
    /// Seconds after midnight. The value can be negative or longer than a day.
    time: i32,
}

/// Offsets of a zone in seconds east of UTC, and its summer time.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Rule {
    standard: i32,
    summer: Option<(i32, Change, Change)>,
}

const DAY: i64 = 86_400;

impl Rule {
    /// Reads the form of the POSIX variable TZ, like `EST5EDT,M3.2.0,M11.1.0`.
    pub fn parse(text: &str) -> Option<Self> {
        let rest = after_name(text)?;
        let (west, rest) = time(rest)?;
        let standard = -west;
        if rest.is_empty() {
            return Some(Self { standard, summer: None });
        }
        let rest = after_name(rest)?;
        let (offset, rest) = if rest.starts_with(',') {
            (standard + 3600, rest)
        } else {
            let (west, rest) = time(rest)?;
            (-west, rest)
        };
        let (start, rest) = change(rest)?;
        let (end, rest) = change(rest)?;
        rest.is_empty().then_some(Self { standard, summer: Some((offset, start, end)) })
    }

    /// Seconds east of UTC at a Unix time.
    pub fn offset(&self, unix: i64) -> i32 {
        let year = DateTime::from_unix(unix + i64::from(self.standard)).year;
        let (Some((summer, ..)), Some((start, end))) = (self.summer, self.changes(year)) else {
            return self.standard;
        };
        let in_summer = if start < end {
            (start..end).contains(&unix)
        } else {
            !(end..start).contains(&unix)
        };
        if in_summer { summer } else { self.standard }
    }

    /// Start and end of the summer time in a year, as Unix times.
    fn changes(&self, year: i32) -> Option<(i64, i64)> {
        let (summer, start, end) = self.summer?;
        Some((start.local(year) - i64::from(self.standard), end.local(year) - i64::from(summer)))
    }
}

/// Offset, short name and summer mark of the standard time of a rule, and of its summer time.
fn time_kinds(rule: &'static str) -> Vec<(i32, &'static str, bool)> {
    let name = |text: &'static str| {
        let rest = after_name(text)?;
        Some((text[..text.len() - rest.len()].trim_matches(['<', '>']), rest))
    };
    let parsed = Rule::parse(rule);
    let (first, rest) = name(rule).unwrap_or(("UTC", ""));
    let mut kinds = vec![(parsed.map_or(0, |rule| rule.standard), first, false)];
    let second = time(rest).and_then(|(_, rest)| name(rest));
    if let (Some((summer, ..)), Some((second, _))) = (parsed.and_then(|rule| rule.summer), second) {
        kinds.push((summer, second, true));
    }
    kinds
}

impl Change {
    fn local(self, year: i32) -> i64 {
        let first = days(year, self.month, 1);
        let ahead = i64::from((self.weekday + 7 - weekday(first)) % 7);
        let mut day = ahead + 7 * (i64::from(self.week) - 1);
        if day >= i64::from(days_in_month(year, self.month)) {
            day -= 7;
        }
        (first + day) * DAY + i64::from(self.time)
    }
}

/// Text after the short name of a zone: letters, or any characters in angle brackets.
fn after_name(text: &str) -> Option<&str> {
    match text.strip_prefix('<') {
        Some(quoted) => quoted.split_once('>').map(|(_, rest)| rest),
        None => {
            let end = text.find(|c: char| !c.is_ascii_alphabetic()).unwrap_or(text.len());
            (end >= 3).then(|| &text[end..])
        }
    }
}

/// Time in the form `[+-]hh[:mm[:ss]]`, in seconds.
fn time(text: &str) -> Option<(i32, &str)> {
    let (sign, digits) = match text.as_bytes().first()? {
        b'-' => (-1, &text[1..]),
        b'+' => (1, &text[1..]),
        _ => (1, text),
    };
    let end = digits.find(|c: char| !c.is_ascii_digit() && c != ':').unwrap_or(digits.len());
    let (value, rest) = digits.split_at(end);
    let mut seconds = 0;
    let mut unit = 3600;
    for part in value.split(':') {
        seconds += part.parse::<u8>().ok().map(i32::from)? * unit;
        unit /= 60;
    }
    Some((sign * seconds, rest))
}

/// Change in the form `,Mm.w.d[/time]`. The usual time is two o'clock.
fn change(text: &str) -> Option<(Change, &str)> {
    let text = text.strip_prefix(",M")?;
    let end = text.find([',', '/']).unwrap_or(text.len());
    let (date, rest) = text.split_at(end);
    let mut parts = date.split('.').map(|part| part.parse::<u8>().ok());
    let (month, week, weekday) = (parts.next()??, parts.next()??, parts.next()??);
    if parts.next().is_some() || !(1..=12).contains(&month) || !(1..=5).contains(&week) || weekday > 6 {
        return None;
    }
    let (time, rest) = match rest.strip_prefix('/') {
        Some(rest) => time(rest)?,
        None => (7200, rest),
    };
    Some((Change { month, week, weekday, time }, rest))
}

/// Days from 1970-01-01 to a date.
fn days(year: i32, month: u8, day: u8) -> i64 {
    // The year starts in March, so the leap day is its last day.
    let year = i64::from(year) - i64::from(month < 3);
    let era = year.div_euclid(400);
    let of_era = year.rem_euclid(400);
    let of_year = (153 * ((i64::from(month) + 9) % 12) + 2) / 5 + i64::from(day) - 1;
    era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year - 719_468
}

/// Weekday of a day since 1970-01-01. Sunday is 0.
fn weekday(days: i64) -> u8 {
    (days + 4).rem_euclid(7) as u8
}

pub fn days_in_month(year: i32, month: u8) -> u8 {
    match month {
        2 if year % 4 == 0 && (year % 100 != 0 || year % 400 == 0) => 29,
        2 => 28,
        4 | 6 | 9 | 11 => 30,
        _ => 31,
    }
}

const WEEKDAYS: [&str; 7] = ["Sunday", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday"];
const MONTHS: [&str; 12] = [
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
    "November", "December",
];

/// Date and time without a zone.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct DateTime {
    pub year: i32,
    pub month: u8,
    pub day: u8,
    /// Sunday is 0.
    pub weekday: u8,
    pub hour: u8,
    pub minute: u8,
    pub second: u8,
}

impl DateTime {
    /// Date and time in UTC. Add the offset of a zone first to get its local time.
    pub fn from_unix(seconds: i64) -> Self {
        let day = seconds.div_euclid(DAY);
        let time = seconds.rem_euclid(DAY) as u32;
        let shifted = day + 719_468;
        let era = shifted.div_euclid(146_097);
        let of_era = shifted.rem_euclid(146_097);
        let year = (of_era - of_era / 1460 + of_era / 36_524 - of_era / 146_096) / 365;
        let of_year = of_era - (365 * year + year / 4 - year / 100);
        let month = (5 * of_year + 2) / 153;
        let of_month = of_year - (153 * month + 2) / 5 + 1;
        let month = if month < 10 { month + 3 } else { month - 9 } as u8;
        Self {
            year: (year + era * 400) as i32 + i32::from(month < 3),
            month,
            day: of_month as u8,
            weekday: weekday(day),
            hour: (time / 3600) as u8,
            minute: (time / 60 % 60) as u8,
            second: (time % 60) as u8,
        }
    }

    /// Unix time of a date in UTC.
    pub fn to_unix(&self) -> i64 {
        let time = i64::from(self.hour) * 3600 + i64::from(self.minute) * 60 + i64::from(self.second);
        days(self.year, self.month, self.day) * DAY + time
    }

    /// Local time of a zone at a Unix time.
    pub fn local(seconds: i64, zone: Zone) -> Self {
        Self::from_unix(seconds + i64::from(zone.offset(seconds)))
    }

    /// Date of the menu bar, as in `Wed Dec 23`.
    pub fn short_date(&self) -> String {
        format!("{} {} {}", &WEEKDAYS[usize::from(self.weekday)][..3], self.short_month(), self.day)
    }

    /// Date of the calendar, as in `Wednesday, December 23`.
    pub fn long_date(&self) -> String {
        format!("{}, {} {}", WEEKDAYS[usize::from(self.weekday)], MONTHS[usize::from(self.month) - 1], self.day)
    }

    fn short_month(&self) -> &'static str {
        &MONTHS[usize::from(self.month) - 1][..3]
    }

    pub fn month(&self) -> Month {
        Month { year: self.year, month: self.month }
    }
}

/// Offset from UTC for a person, as in `UTC+5:30`.
pub fn offset_text(seconds: i32) -> String {
    let sign = if seconds < 0 { '-' } else { '+' };
    let minutes = seconds.unsigned_abs() / 60;
    match (minutes / 60, minutes % 60) {
        (0, 0) => String::from("UTC"),
        (hours, 0) => format!("UTC{sign}{hours}"),
        (hours, minutes) => format!("UTC{sign}{hours}:{minutes:02}"),
    }
}

/// Page of a calendar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Month {
    pub year: i32,
    pub month: u8,
}

impl Month {
    pub fn next(self) -> Self {
        if self.month == 12 { Self { year: self.year + 1, month: 1 } } else { Self { month: self.month + 1, ..self } }
    }

    pub fn previous(self) -> Self {
        if self.month == 1 { Self { year: self.year - 1, month: 12 } } else { Self { month: self.month - 1, ..self } }
    }

    /// Title of the page, as in `December 2026`.
    pub fn title(self) -> String {
        format!("{} {}", MONTHS[usize::from(self.month) - 1], self.year)
    }

    pub fn days(self) -> u8 {
        days_in_month(self.year, self.month)
    }

    /// Number of empty places before the first day. The week starts on Monday.
    pub fn lead(self) -> u8 {
        (weekday(days(self.year, self.month, 1)) + 6) % 7
    }
}

/// How the clock counts the hours.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum ClockStyle {
    #[default]
    Hours24,
    Hours12,
}

impl ClockStyle {
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Hours24 => "24h",
            Self::Hours12 => "12h",
        }
    }

    pub fn parse(text: &str) -> Option<Self> {
        [Self::Hours24, Self::Hours12].into_iter().find(|style| style.as_str() == text)
    }

    /// Hours and minutes, as in `14:05` or `2:05 PM`.
    pub fn time(self, at: &DateTime) -> String {
        match self {
            Self::Hours24 => format!("{:02}:{:02}", at.hour, at.minute),
            Self::Hours12 => {
                let hour = if at.hour % 12 == 0 { 12 } else { at.hour % 12 };
                format!("{hour}:{:02} {}", at.minute, if at.hour < 12 { "AM" } else { "PM" })
            }
        }
    }
}

/// Settings of the clock.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TimeConfig {
    /// Zone that the user chose. Without a choice the system uses what it finds on the disks.
    pub zone: Option<Zone>,
    pub clock: ClockStyle,
    /// CranOS asks time servers.
    pub network: bool,
}

impl Default for TimeConfig {
    fn default() -> Self {
        Self::new()
    }
}

impl TimeConfig {
    pub const fn new() -> Self {
        Self { zone: None, clock: ClockStyle::Hours24, network: true }
    }
}

/// Date of a file in a list, as in `Today, 14:05` or `Dec 3, 2025, 14:05`.
pub fn file_date(at: i64, now: i64, zone: Zone, clock: ClockStyle) -> String {
    let (date, today) = (DateTime::local(at, zone), DateTime::local(now, zone));
    let time = clock.time(&date);
    match days(today.year, today.month, today.day) - days(date.year, date.month, date.day) {
        0 => format!("Today, {time}"),
        1 => format!("Yesterday, {time}"),
        _ => format!("{} {}, {}, {time}", date.short_month(), date.day, date.year),
    }
}
