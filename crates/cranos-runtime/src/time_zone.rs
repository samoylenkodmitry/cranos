#![forbid(unsafe_code)]
//! Local time: time zones with their summer time, dates, and the text of the clock.
//!
//! The table `time_zones.txt` has the present rule of each zone, and the rule before it when a
//! country changed its law in 2026. A date before an older law can therefore be an hour off. The
//! hardware clock and all stored times stay in UTC.

use alloc::{string::String, vec::Vec};

const TABLE: &str = include_str!("time_zones.txt");
const GUEST_BLOCK_MARK: &[u8] = b"CRNZONE1";

const fn bytes_starts_with(haystack: &[u8], offset: usize, needle: &[u8]) -> bool {
    if offset + needle.len() > haystack.len() {
        return false;
    }
    let mut i = 0;
    while i < needle.len() {
        if haystack[offset + i] != needle[i] {
            return false;
        }
        i += 1;
    }
    true
}

const fn compute_table_bounds(bytes: &[u8]) -> (usize, usize, usize) {
    let mut off = 0;
    let mut until_start = bytes.len();
    let mut link_start = bytes.len();
    let mut rules_start = bytes.len();
    while off < bytes.len() {
        if bytes[off] == b'#' {
        } else if bytes_starts_with(bytes, off, b"until ") {
            if until_start == bytes.len() {
                until_start = off;
            }
        } else if bytes_starts_with(bytes, off, b"link ") {
            if link_start == bytes.len() {
                link_start = off;
            }
        } else {
            rules_start = off;
            break;
        }
        while off < bytes.len() && bytes[off] != b'\n' {
            off += 1;
        }
        if off < bytes.len() {
            off += 1;
        }
    }
    if link_start > rules_start {
        link_start = rules_start;
    }
    if until_start > link_start {
        until_start = link_start;
    }
    (until_start, link_start, rules_start)
}

const TABLE_BOUNDS: (usize, usize, usize) = compute_table_bounds(TABLE.as_bytes());

fn until_section() -> &'static str {
    &TABLE[TABLE_BOUNDS.0..TABLE_BOUNDS.1]
}

fn link_section() -> &'static str {
    &TABLE[TABLE_BOUNDS.1..TABLE_BOUNDS.2]
}

fn rules_section() -> &'static str {
    &TABLE[TABLE_BOUNDS.2..]
}

fn is_valid_token(name: &str) -> bool {
    !name.is_empty() && !name.bytes().any(|b| matches!(b, b' ' | b'\n' | b'\r'))
}

// Finds `name` as a space/line-delimited token inside `haystack`, returning `(line, match_start_in_line)`.
fn find_token_line(haystack: &'static str, name: &str) -> Option<(&'static str, usize)> {
    if !is_valid_token(name) {
        return None;
    }
    let hb = haystack.as_bytes();
    let mut pos = 0;
    while let Some(rel) = haystack[pos..].find(name) {
        let start = pos + rel;
        let end = start + name.len();
        let left_ok = start > 0 && hb[start - 1] == b' ';
        let right_ok = end == hb.len() || matches!(hb[end], b' ' | b'\n' | b'\r');
        if left_ok && right_ok {
            let line_start = hb[..start]
                .iter()
                .rposition(|&b| b == b'\n')
                .map_or(0, |i| i + 1);
            let line_end = hb[end..]
                .iter()
                .position(|&b| b == b'\n')
                .map_or(hb.len(), |i| end + i);
            let line = haystack[line_start..line_end].trim_end_matches('\r');
            if !line.starts_with('#') {
                return Some((line, start - line_start));
            }
        }
        pos = start + 1;
    }
    None
}

fn until(name: &str) -> Option<(i64, &'static str)> {
    for line in until_section().lines() {
        let Some(rest) = line.strip_prefix("until ") else {
            break;
        };
        if !rest.as_bytes().ends_with(name.as_bytes()) {
            continue;
        }
        let Some((end_str, tail)) = rest.split_once(' ') else {
            continue;
        };
        let Some((rule, zname)) = tail.split_once(' ') else {
            continue;
        };
        if zname == name {
            return end_str.parse().ok().map(|end| (end, rule));
        }
    }
    None
}

struct AllZones {
    untils: [(&'static str, i64, &'static str); 16],
    until_len: usize,
    until_overflow: bool,
    rule_lines: core::str::Lines<'static>,
    current_rule: &'static str,
    current_names: core::str::Split<'static, char>,
}

impl AllZones {
    fn new() -> Self {
        let mut untils = [("", 0i64, ""); 16];
        let mut until_len = 0usize;
        let mut until_overflow = false;
        for line in until_section().lines() {
            let Some(rest) = line.strip_prefix("until ") else {
                break;
            };
            if let Some((end_str, tail)) = rest.split_once(' ')
                && let Some((rule, name)) = tail.split_once(' ')
                && let Ok(end) = end_str.parse::<i64>()
            {
                if until_len < untils.len() {
                    untils[until_len] = (name, end, rule);
                    until_len += 1;
                } else {
                    until_overflow = true;
                }
            }
        }
        Self {
            untils,
            until_len,
            until_overflow,
            rule_lines: rules_section().lines(),
            current_rule: "",
            current_names: "".split(' '),
        }
    }

    fn lookup_until(&self, name: &str) -> Option<(i64, &'static str)> {
        for &(z, end, rule) in &self.untils[..self.until_len] {
            if z == name {
                return Some((end, rule));
            }
        }
        if self.until_overflow {
            until(name)
        } else {
            None
        }
    }
}

impl Iterator for AllZones {
    type Item = Zone;

    fn next(&mut self) -> Option<Self::Item> {
        loop {
            for name in &mut self.current_names {
                if !name.is_empty() {
                    return Some(Zone {
                        name,
                        rule: self.current_rule,
                        until: self.lookup_until(name),
                    });
                }
            }
            loop {
                let line = self.rule_lines.next()?;
                if line.starts_with('#') || line.starts_with("until ") || line.starts_with("link ")
                {
                    continue;
                }
                if let Some((rule, names)) = line.split_once(' ') {
                    self.current_rule = rule;
                    self.current_names = names.split(' ');
                    break;
                }
            }
        }
    }
}

/// Zone of the table, like `Asia/Tokyo`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Zone {
    name: &'static str,
    rule: &'static str,
    until: Option<(i64, &'static str)>,
}

impl Zone {
    pub const UTC: Self = Self {
        name: "UTC",
        rule: "UTC0",
        until: None,
    };

    pub fn all() -> impl Iterator<Item = Self> {
        AllZones::new()
    }

    pub fn find(name: &str) -> Option<Self> {
        let rules = rules_section();
        let (line, match_off) = find_token_line(rules, name)?;
        if line.starts_with("until ") || line.starts_with("link ") {
            return None;
        }
        let (rule, names) = line.split_once(' ')?;
        let zone_list_start = rule.len() + 1;
        if match_off < zone_list_start || !names.split(' ').any(|z| z == name) {
            return None;
        }
        let canonical = names.split(' ').find(|z| *z == name)?;
        Some(Self {
            name: canonical,
            rule,
            until: until(canonical),
        })
    }

    /// Zone of a Linux system from the target of its link `/etc/localtime`. The name can be old.
    pub fn from_link(target: &str) -> Option<Self> {
        let (_, name) = target.split_once("/zoneinfo/")?;
        let name = name.strip_prefix("posix/").unwrap_or(name);
        Self::find(name).or_else(|| {
            let (line, match_off) = find_token_line(link_section(), name)?;
            let tail = line.strip_prefix("link ")?;
            let (canonical, old_list) = tail.split_once(' ')?;
            let alias_start = "link ".len() + canonical.len() + 1;
            if match_off < alias_start || !old_list.split(' ').any(|old| old == name) {
                return None;
            }
            Self::find(canonical)
        })
    }

    pub const fn name(self) -> &'static str {
        self.name
    }

    /// Part of the name before the city, like `Asia`.
    pub fn region(self) -> &'static str {
        self.name.split('/').next().unwrap_or(self.name)
    }

    /// Writes the list display city into `out` with zero heap allocations once `out` has capacity.
    pub fn write_city(self, out: &mut String) {
        out.clear();
        let mut parts = self.name.split('/').skip(1);
        match (parts.next(), parts.next()) {
            (Some(state), Some(city)) => {
                push_replacing_underscore(out, city);
                out.push_str(", ");
                push_replacing_underscore(out, state);
            }
            (Some(city), None) => push_replacing_underscore(out, city),
            _ => push_replacing_underscore(out, self.name),
        }
    }

    /// City for a list. A state or a country follows when the name has one.
    pub fn city(self) -> String {
        let mut out = String::with_capacity(self.name.len() + 2);
        self.write_city(&mut out);
        out
    }

    /// Seconds east of UTC at a Unix time.
    pub fn offset(self, unix: i64) -> i32 {
        let rule = self
            .until
            .filter(|(end, _)| unix < *end)
            .map_or(self.rule, |(_, rule)| rule);
        Rule::parse(rule).map_or(0, |rule| rule.offset(unix))
    }

    // Encodes TZif3 bytes by calling `emit_chunk` cleanly without intermediate allocations.
    fn encode_tzif(self, mut emit_chunk: impl FnMut(&[u8])) {
        let mut changes = [(0i64, 0u8); 32];
        let mut change_len = 1usize;
        let (base_kinds, mut kind_len) =
            time_kinds_array(self.until.map_or(self.rule, |(_, rule)| rule));
        let mut kinds = [base_kinds[0], base_kinds[1], (0, "", false), (0, "", false)];
        if let Some((end, rule)) = self.until {
            let last = DateTime::from_unix(end).year;
            if let Some(parsed) = Rule::parse(rule) {
                for year in last - 9..=last {
                    if let Some((on, off)) = parsed.changes(year) {
                        if on < end && change_len < changes.len() {
                            changes[change_len] = (on, 1);
                            change_len += 1;
                        }
                        if off < end && change_len < changes.len() {
                            changes[change_len] = (off, 0);
                            change_len += 1;
                        }
                    }
                }
            }
            changes[..change_len].sort_unstable();
            let (now_kinds, _) = time_kinds_array(self.rule);
            if change_len < changes.len() {
                changes[change_len] = (end, kind_len as u8);
                change_len += 1;
            }
            if kind_len < kinds.len() {
                kinds[kind_len] = now_kinds[usize::from(self.offset(end) != now_kinds[0].0)];
                kind_len += 1;
            }
        }

        let active_kinds = &kinds[..kind_len];
        let active_changes = &changes[..change_len];
        let mut names_buf = [0u8; 64];
        let mut names_len = 0usize;
        let mut overflow_names = Vec::new();
        let total_names_len: usize = active_kinds.iter().map(|k| k.1.len() + 1).sum();
        let names_slice: &[u8] = if total_names_len <= names_buf.len() {
            for kind in active_kinds {
                let b = kind.1.as_bytes();
                names_buf[names_len..names_len + b.len()].copy_from_slice(b);
                names_len += b.len();
                names_buf[names_len] = 0;
                names_len += 1;
            }
            &names_buf[..names_len]
        } else {
            overflow_names.reserve(total_names_len);
            for kind in active_kinds {
                overflow_names.extend_from_slice(kind.1.as_bytes());
                overflow_names.push(0);
            }
            overflow_names.as_slice()
        };

        for ch_slice in [&[][..], active_changes] {
            emit_chunk(b"TZif3");
            emit_chunk(&[0; 15]);
            for count in [
                0,
                0,
                0,
                ch_slice.len(),
                active_kinds.len(),
                names_slice.len(),
            ] {
                emit_chunk(&(count as u32).to_be_bytes());
            }
            for &(at, _) in ch_slice {
                emit_chunk(&at.to_be_bytes());
            }
            for &(_, kind) in ch_slice {
                emit_chunk(&[kind]);
            }
            let mut name_at = 0u8;
            for (offset, name, summer) in active_kinds {
                emit_chunk(&offset.to_be_bytes());
                emit_chunk(&[u8::from(*summer), name_at]);
                name_at += name.len() as u8 + 1;
            }
            emit_chunk(names_slice);
        }
        emit_chunk(b"\n");
        emit_chunk(self.rule.as_bytes());
        emit_chunk(b"\n");
    }

    /// Writes the TZif3 zone file into `out` with zero heap allocations once `out` has capacity.
    pub fn write_file(self, out: &mut Vec<u8>) {
        out.clear();
        if out.capacity() < 320 {
            out.reserve(320);
        }
        self.encode_tzif(|chunk| out.extend_from_slice(chunk));
    }

    /// Zone file for the C library and for programs that read `/etc/localtime`.
    ///
    /// The file has a change of the clock in the past. The C library uses the rule at the end of
    /// the file only after the last change. An earlier rule has its changes of ten years before
    /// it. Version 3 of the format allows a rule with a negative hour, as in Greenland.
    pub fn file(self) -> Vec<u8> {
        let mut out = Vec::with_capacity(320);
        self.write_file(&mut out);
        out
    }

    /// Writes the guest zone block into `out` with zero heap allocations once `out` has capacity.
    pub fn write_guest_block(self, out: &mut Vec<u8>) {
        out.clear();
        out.extend_from_slice(GUEST_BLOCK_MARK);
        let name = if self == Self::UTC { "" } else { self.name };
        let name_bytes = name.as_bytes();
        let copy_len = name_bytes.len().min(64);
        out.extend_from_slice(&name_bytes[..copy_len]);
        out.resize(GUEST_BLOCK_MARK.len() + 64, 0);
        let len_off = out.len();
        out.extend_from_slice(&[0u8; 4]);
        if self != Self::UTC {
            let file_start = out.len();
            self.encode_tzif(|chunk| out.extend_from_slice(chunk));
            let file_len = out.len() - file_start;
            out[len_off..len_off + 4].copy_from_slice(&(file_len as u32).to_le_bytes());
        }
    }

    /// Zone for a guest that starts from its saved memory. `cranos_snap_wait.c` reads it.
    ///
    /// The mark comes first, then the name in 64 bytes, the length of the zone file and the file.
    /// UTC has an empty name, because the saved memory can still have another zone.
    pub fn guest_block(self) -> Vec<u8> {
        let mut block = Vec::with_capacity(if self == Self::UTC { 76 } else { 400 });
        self.write_guest_block(&mut block);
        block
    }

    /// Reads the name back from a block.
    pub fn from_guest_block(block: &[u8]) -> Option<Self> {
        let name = block.strip_prefix(GUEST_BLOCK_MARK)?.get(..64)?;
        let name = core::str::from_utf8(name.split(|byte| *byte == 0).next()?).ok()?;
        if name.is_empty() {
            Some(Self::UTC)
        } else {
            Self::find(name)
        }
    }

    /// Writes the Linux guest start script with this zone into `out` with zero heap allocations
    /// once `out` has capacity.
    pub fn write_guest_script(self, script: &str, out: &mut String) {
        out.clear();
        let Some((shell, rest)) = script.split_once('\n').filter(|_| self != Self::UTC) else {
            out.push_str(script);
            return;
        };
        let name = self.name;
        out.push_str(shell);
        out.push_str("\nif mkdir -p /etc/zoneinfo");
        if let Some((folder, _)) = name.rsplit_once('/') {
            out.push('/');
            out.push_str(folder);
        }
        out.push_str(" && printf '");

        // Stream encoded TZif bytes directly through a 256-byte ASCII octal batch buffer.
        let mut esc_batch = [0u8; 256];
        let mut bi = 0usize;
        self.encode_tzif(|chunk| {
            for &byte in chunk {
                if bi + 4 > esc_batch.len() {
                    if let Ok(s) = core::str::from_utf8(&esc_batch[..bi]) {
                        out.push_str(s);
                    }
                    bi = 0;
                }
                esc_batch[bi] = b'\\';
                esc_batch[bi + 1] = b'0' + (byte >> 6);
                esc_batch[bi + 2] = b'0' + ((byte >> 3) & 7);
                esc_batch[bi + 3] = b'0' + (byte & 7);
                bi += 4;
            }
        });
        if bi > 0
            && let Ok(s) = core::str::from_utf8(&esc_batch[..bi])
        {
            out.push_str(s);
        }

        out.push_str("' >/etc/zoneinfo/");
        out.push_str(name);
        out.push_str("; then\nexport TZDIR=/etc/zoneinfo TZ=");
        out.push_str(name);
        out.push_str("\nfi\n");
        out.push_str(rest);
    }

    /// Start script of a Linux guest with this zone. The new lines follow the first line.
    ///
    /// They write the zone file, because an image has only the zone UTC. They also name the zone:
    /// a program with its own data, like a browser, needs the name. A guest that cannot write the
    /// file keeps UTC.
    pub fn guest_script(self, script: String) -> String {
        if self == Self::UTC || !script.contains('\n') {
            return script;
        }
        let mut out = String::with_capacity(script.len() + 1400);
        self.write_guest_script(&script, &mut out);
        out
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Change {
    month: u8,
    week: u8,
    weekday: u8,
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
            return Some(Self {
                standard,
                summer: None,
            });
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
        rest.is_empty().then_some(Self {
            standard,
            summer: Some((offset, start, end)),
        })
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

    fn changes(&self, year: i32) -> Option<(i64, i64)> {
        let (summer, start, end) = self.summer?;
        Some((
            start.local(year) - i64::from(self.standard),
            end.local(year) - i64::from(summer),
        ))
    }
}

// Offset, short name and summer mark of the standard time of a rule, and of its summer time.
fn time_kinds_array(rule: &'static str) -> ([(i32, &'static str, bool); 2], usize) {
    let name = |text: &'static str| {
        let rest = after_name(text)?;
        Some((
            text[..text.len() - rest.len()].trim_matches(['<', '>']),
            rest,
        ))
    };
    let parsed = Rule::parse(rule);
    let (first, rest) = name(rule).unwrap_or(("UTC", ""));
    let mut kinds = [
        (parsed.map_or(0, |rule| rule.standard), first, false),
        (0, "", false),
    ];
    let mut len = 1;
    let second = time(rest).and_then(|(_, rest)| name(rest));
    if let (Some((summer, ..)), Some((second, _))) = (parsed.and_then(|rule| rule.summer), second) {
        kinds[1] = (summer, second, true);
        len = 2;
    }
    (kinds, len)
}

fn push_replacing_underscore(out: &mut String, s: &str) {
    for (i, part) in s.split('_').enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(part);
    }
}

fn push_u8_2d(out: &mut String, v: u8) {
    let buf = [b'0' + (v / 10), b'0' + (v % 10)];
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

fn push_u32_dec(out: &mut String, mut v: u32) {
    let mut buf = [0u8; 10];
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (v % 10) as u8;
        v /= 10;
        if v == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[i..]) {
        out.push_str(s);
    }
}

fn push_i32_dec(out: &mut String, v: i32) {
    if v < 0 {
        out.push('-');
    }
    push_u32_dec(out, v.unsigned_abs());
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

fn after_name(text: &str) -> Option<&str> {
    match text.strip_prefix('<') {
        Some(quoted) => quoted.split_once('>').map(|(_, rest)| rest),
        None => {
            let end = text
                .find(|c: char| !c.is_ascii_alphabetic())
                .unwrap_or(text.len());
            (end >= 3).then(|| &text[end..])
        }
    }
}

fn time(text: &str) -> Option<(i32, &str)> {
    let (sign, digits) = match text.as_bytes().first()? {
        b'-' => (-1, &text[1..]),
        b'+' => (1, &text[1..]),
        _ => (1, text),
    };
    let end = digits
        .find(|c: char| !c.is_ascii_digit() && c != ':')
        .unwrap_or(digits.len());
    let (value, rest) = digits.split_at(end);
    let mut seconds = 0;
    let mut unit = 3600;
    for part in value.split(':') {
        seconds += part.parse::<u8>().ok().map(i32::from)? * unit;
        unit /= 60;
    }
    Some((sign * seconds, rest))
}

fn change(text: &str) -> Option<(Change, &str)> {
    let text = text.strip_prefix(",M")?;
    let end = text.find([',', '/']).unwrap_or(text.len());
    let (date, rest) = text.split_at(end);
    let mut parts = date.split('.').map(|part| part.parse::<u8>().ok());
    let (month, week, weekday) = (parts.next()??, parts.next()??, parts.next()??);
    if parts.next().is_some()
        || !(1..=12).contains(&month)
        || !(1..=5).contains(&week)
        || weekday > 6
    {
        return None;
    }
    let (time, rest) = match rest.strip_prefix('/') {
        Some(rest) => time(rest)?,
        None => (7200, rest),
    };
    Some((
        Change {
            month,
            week,
            weekday,
            time,
        },
        rest,
    ))
}

fn days(year: i32, month: u8, day: u8) -> i64 {
    // The year starts in March, so the leap day is its last day.
    let year = i64::from(year) - i64::from(month < 3);
    let era = year.div_euclid(400);
    let of_era = year.rem_euclid(400);
    let of_year = (153 * ((i64::from(month) + 9) % 12) + 2) / 5 + i64::from(day) - 1;
    era * 146_097 + of_era * 365 + of_era / 4 - of_era / 100 + of_year - 719_468
}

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

const WEEKDAYS: [&str; 7] = [
    "Sunday",
    "Monday",
    "Tuesday",
    "Wednesday",
    "Thursday",
    "Friday",
    "Saturday",
];
const MONTHS: [&str; 12] = [
    "January",
    "February",
    "March",
    "April",
    "May",
    "June",
    "July",
    "August",
    "September",
    "October",
    "November",
    "December",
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
        let time =
            i64::from(self.hour) * 3600 + i64::from(self.minute) * 60 + i64::from(self.second);
        days(self.year, self.month, self.day) * DAY + time
    }

    /// Local time of a zone at a Unix time.
    pub fn local(seconds: i64, zone: Zone) -> Self {
        Self::from_unix(seconds + i64::from(zone.offset(seconds)))
    }

    /// Writes the menu-bar date (`Wed Dec 23`) into `out` with zero heap allocations once `out`
    /// has capacity.
    pub fn write_short_date(&self, out: &mut String) {
        out.clear();
        self.append_short_date(out);
    }

    fn append_short_date(&self, out: &mut String) {
        out.push_str(&WEEKDAYS[usize::from(self.weekday)][..3]);
        out.push(' ');
        out.push_str(self.short_month());
        out.push(' ');
        push_u32_dec(out, u32::from(self.day));
    }

    /// Date of the menu bar, as in `Wed Dec 23`.
    pub fn short_date(&self) -> String {
        let mut out = String::with_capacity(12);
        self.append_short_date(&mut out);
        out
    }

    /// Writes the calendar date (`Wednesday, December 23`) into `out` with zero heap allocations
    /// once `out` has capacity.
    pub fn write_long_date(&self, out: &mut String) {
        out.clear();
        out.push_str(WEEKDAYS[usize::from(self.weekday)]);
        out.push_str(", ");
        out.push_str(MONTHS[usize::from(self.month) - 1]);
        out.push(' ');
        push_u32_dec(out, u32::from(self.day));
    }

    /// Date of the calendar, as in `Wednesday, December 23`.
    pub fn long_date(&self) -> String {
        let mut out = String::with_capacity(28);
        self.write_long_date(&mut out);
        out
    }

    fn short_month(&self) -> &'static str {
        &MONTHS[usize::from(self.month) - 1][..3]
    }

    pub fn month(&self) -> Month {
        Month {
            year: self.year,
            month: self.month,
        }
    }
}

/// Writes the human-readable UTC offset (for example `UTC+5:30`) into `out` with zero heap
/// allocations once `out` has capacity.
pub fn write_offset_text(seconds: i32, out: &mut String) {
    out.clear();
    let sign = if seconds < 0 { '-' } else { '+' };
    let minutes = seconds.unsigned_abs() / 60;
    out.push_str("UTC");
    match (minutes / 60, minutes % 60) {
        (0, 0) => {}
        (hours, 0) => {
            out.push(sign);
            push_u32_dec(out, hours);
        }
        (hours, mins) => {
            out.push(sign);
            push_u32_dec(out, hours);
            out.push(':');
            push_u8_2d(out, mins as u8);
        }
    }
}

/// Offset from UTC for a person, as in `UTC+5:30`.
pub fn offset_text(seconds: i32) -> String {
    let mut out = String::with_capacity(12);
    write_offset_text(seconds, &mut out);
    out
}

/// Page of a calendar.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Month {
    pub year: i32,
    pub month: u8,
}

impl Month {
    pub fn next(self) -> Self {
        if self.month == 12 {
            Self {
                year: self.year + 1,
                month: 1,
            }
        } else {
            Self {
                month: self.month + 1,
                ..self
            }
        }
    }

    pub fn previous(self) -> Self {
        if self.month == 1 {
            Self {
                year: self.year - 1,
                month: 12,
            }
        } else {
            Self {
                month: self.month - 1,
                ..self
            }
        }
    }

    /// Writes the page title (`December 2026`) into `out` with zero heap allocations once `out` has
    /// capacity.
    pub fn write_title(self, out: &mut String) {
        out.clear();
        out.push_str(MONTHS[usize::from(self.month) - 1]);
        out.push(' ');
        push_i32_dec(out, self.year);
    }

    /// Title of the page, as in `December 2026`.
    pub fn title(self) -> String {
        let mut out = String::with_capacity(16);
        self.write_title(&mut out);
        out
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
        [Self::Hours24, Self::Hours12]
            .into_iter()
            .find(|style| style.as_str() == text)
    }

    /// Writes hours and minutes into `out` with zero heap allocations once `out` has capacity.
    pub fn write_time(self, at: &DateTime, out: &mut String) {
        out.clear();
        self.append_time(at, out);
    }

    fn append_time(self, at: &DateTime, out: &mut String) {
        match self {
            Self::Hours24 => {
                push_u8_2d(out, at.hour);
                out.push(':');
                push_u8_2d(out, at.minute);
            }
            Self::Hours12 => {
                let hour = if at.hour.is_multiple_of(12) {
                    12
                } else {
                    at.hour % 12
                };
                push_u32_dec(out, u32::from(hour));
                out.push(':');
                push_u8_2d(out, at.minute);
                out.push_str(if at.hour < 12 { " AM" } else { " PM" });
            }
        }
    }

    /// Hours and minutes, as in `14:05` or `2:05 PM`.
    pub fn time(self, at: &DateTime) -> String {
        let mut out = String::with_capacity(8);
        self.append_time(at, &mut out);
        out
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
        Self {
            zone: None,
            clock: ClockStyle::Hours24,
            network: true,
        }
    }
}

/// Writes the file list date into `out` with zero heap allocations once `out` has capacity.
pub fn write_file_date(at: i64, now: i64, zone: Zone, clock: ClockStyle, out: &mut String) {
    out.clear();
    let (date, today) = (DateTime::local(at, zone), DateTime::local(now, zone));
    match days(today.year, today.month, today.day) - days(date.year, date.month, date.day) {
        0 => out.push_str("Today, "),
        1 => out.push_str("Yesterday, "),
        _ => {
            out.push_str(date.short_month());
            out.push(' ');
            push_u32_dec(out, u32::from(date.day));
            out.push_str(", ");
            push_i32_dec(out, date.year);
            out.push_str(", ");
        }
    }
    clock.append_time(&date, out);
}

/// Date of a file in a list, as in `Today, 14:05` or `Dec 3, 2025, 14:05`.
pub fn file_date(at: i64, now: i64, zone: Zone, clock: ClockStyle) -> String {
    let mut out = String::with_capacity(28);
    write_file_date(at, now, zone, clock, &mut out);
    out
}
