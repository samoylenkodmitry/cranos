//! The USB sticks of a person, from the plug to the pull.
//!
//! Each stick has a storage guest of its own. The guest starts when somebody opens a volume of the
//! stick, so a stick that nobody opens costs nothing. The names of the volumes never come back in one
//! session of CranOS. A request to a stick that is gone cannot reach the next one.

#![forbid(unsafe_code)]

use crate::stick::Volume;
use alloc::string::String;
use alloc::vec::Vec;

/// So many sticks can be open at the same time.
pub const OPEN: usize = 4;
/// Start of the name of a volume, like `usb1`.
pub const PREFIX: &str = "usb";

const FULL: &str = "Four USB sticks are open already. Eject one of them first.";
const EJECTED: &str = "This stick is ejected. Pull it out and plug it in again to open it.";
const GIVEN_UP: &str =
    "The file service of this stick ended two times. Pull the stick out and plug it in again.";
const GONE: &str = "The USB stick is not there any more.";
const ENDS: &str = "The stick is being ejected.";

/// A volume with its name in this session.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Named {
    /// Like `usb1`. It is the first part of each path on the volume.
    pub name: String,
    /// The name for a person. Two sticks in the computer never have the same one, and it stays the
    /// same until the stick is pulled out.
    pub title: String,
    pub volume: Volume,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum State {
    // Nobody opened the stick yet, or its guest could not start. The text says why.
    Closed(Option<String>),
    // The guest at this place has the stick or starts for it. `next` says what the stick is after
    // the end of the guest, when CranOS or the person ends it.
    Open { place: usize, next: Option<Next> },
    Ejected,
    GivenUp,
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Next {
    Ejected,
    Closed(String),
}

/// A stick with at least one volume, or a stick that CranOS still reads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Stick {
    /// The number of the disk. It never comes back.
    pub number: usize,
    pub volumes: Vec<Named>,
    state: State,
    // The guest of this stick ended by itself before.
    crashed: bool,
}

/// What a caller does to open a volume.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Step {
    /// The caller starts the guest at this place for the disk with this number.
    Start { place: usize, number: usize },
    /// The guest at this place starts or runs already.
    Wait { place: usize },
}

/// Why a guest ended.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum End {
    /// The guest did not start. The text says why.
    NotStarted(String),
    /// The guest ran.
    Ran,
}

/// A row for a person.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Row {
    pub vol: String,
    pub title: String,
    pub open: bool,
    /// The guest of the stick ends now.
    pub ends: bool,
}

#[derive(Default)]
pub struct Sticks {
    sticks: Vec<Stick>,
    // The disks behind the guests. A guest can still end when its stick is gone.
    places: [Option<usize>; OPEN],
    last_name: usize,
}

/// Returns true for the name of a volume on a stick.
pub fn is_stick(vol: &str) -> bool {
    vol.strip_prefix(PREFIX)
        .is_some_and(|number| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
}

impl Sticks {
    pub const fn new() -> Self {
        Self {
            sticks: Vec::new(),
            places: [None; OPEN],
            last_name: 0,
        }
    }

    /// Compares the sticks with the disks that are there now, pushing departed disk numbers into
    /// `gone` without allocating in steady state.
    pub fn keep_into(&mut self, mut there: impl FnMut(usize) -> bool, gone: &mut Vec<usize>) {
        gone.clear();
        self.sticks.retain(|stick| {
            let keep = there(stick.number);
            if !keep {
                gone.push(stick.number);
            }
            keep
        });
    }

    /// Compares the sticks with the disks that are there now. Returns the numbers of the disks that
    /// are gone.
    pub fn keep(&mut self, there: impl Fn(usize) -> bool) -> Vec<usize> {
        let mut gone = Vec::new();
        self.keep_into(there, &mut gone);
        gone
    }

    /// Adds a stick after the look at it. A stick without a volume has no row.
    pub fn add(&mut self, number: usize, volumes: Vec<Volume>) -> &Stick {
        let mut named: Vec<Named> = Vec::with_capacity(volumes.len());
        for volume in volumes {
            self.last_name += 1;
            let trimmed = volume.label.trim();
            let base_label: String = if trimmed.is_empty() {
                let mut s = String::with_capacity(20);
                s.push_str("USB Stick ");
                write_size_text_into(volume.len, &mut s);
                s
            } else {
                String::new()
            };
            let base_str = if trimmed.is_empty() {
                base_label.as_str()
            } else {
                trimmed
            };

            let mut suffix = 0usize;
            let mut next = 2usize;
            loop {
                let taken = self
                    .sticks
                    .iter()
                    .flat_map(|stick| &stick.volumes)
                    .chain(&named)
                    .any(|other| matches_suffixed_title(&other.title, base_str, suffix));
                if !taken {
                    break;
                }
                suffix = next;
                next += 1;
            }

            let title = if suffix == 0 {
                if !trimmed.is_empty() {
                    String::from(trimmed)
                } else {
                    base_label
                }
            } else {
                let mut s = String::with_capacity(base_str.len() + 12);
                s.push_str(base_str);
                s.push_str(" (");
                push_usize(&mut s, suffix);
                s.push(')');
                s
            };

            let mut vol_name = String::with_capacity(PREFIX.len() + 6);
            vol_name.push_str(PREFIX);
            push_usize(&mut vol_name, self.last_name);
            named.push(Named {
                name: vol_name,
                title,
                volume,
            });
        }
        self.sticks.push(Stick {
            number,
            volumes: named,
            state: State::Closed(None),
            crashed: false,
        });
        &self.sticks[self.sticks.len() - 1]
    }

    /// Returns the stick with this volume.
    pub fn find(&self, vol: &str) -> Option<&Stick> {
        self.sticks.iter().find(|stick| stick.has(vol))
    }

    fn find_mut(&mut self, vol: &str) -> Result<&mut Stick, String> {
        self.sticks
            .iter_mut()
            .find(|stick| stick.has(vol))
            .ok_or_else(|| GONE.into())
    }

    /// Updates `out` in place with all openable rows, reusing existing `Row` strings with zero
    /// allocations in steady state.
    pub fn write_rows_into(&self, out: &mut Vec<Row>) {
        let mut count = 0usize;
        for stick in self
            .sticks
            .iter()
            .filter(|stick| stick.state != State::Ejected)
        {
            let open = matches!(stick.state, State::Open { .. });
            let ends = matches!(stick.state, State::Open { next: Some(_), .. });
            for named in &stick.volumes {
                if count < out.len() {
                    let row = &mut out[count];
                    row.vol.clear();
                    row.vol.push_str(&named.name);
                    row.title.clear();
                    row.title.push_str(&named.title);
                    row.open = open;
                    row.ends = ends;
                } else {
                    out.push(Row {
                        vol: named.name.clone(),
                        title: named.title.clone(),
                        open,
                        ends,
                    });
                }
                count += 1;
            }
        }
        out.truncate(count);
    }

    /// The volumes that a person can open, in the order of their names.
    pub fn rows(&self) -> Vec<Row> {
        let cap: usize = self
            .sticks
            .iter()
            .filter(|stick| stick.state != State::Ejected)
            .map(|stick| stick.volumes.len())
            .sum();
        let mut rows = Vec::with_capacity(cap);
        self.write_rows_into(&mut rows);
        rows
    }

    /// Opens the stick of this volume.
    pub fn open(&mut self, vol: &str) -> Result<Step, String> {
        let free = self.places.iter().position(Option::is_none);
        let stick = self.find_mut(vol)?;
        match stick.state {
            State::Open { next: Some(_), .. } => Err(ENDS.into()),
            State::Open { place, .. } => Ok(Step::Wait { place }),
            State::Ejected => Err(EJECTED.into()),
            State::GivenUp => Err(GIVEN_UP.into()),
            State::Closed(_) => {
                let place = free.ok_or(FULL)?;
                let number = stick.number;
                stick.state = State::Open { place, next: None };
                self.places[place] = Some(number);
                Ok(Step::Start { place, number })
            }
        }
    }

    /// Returns the place of the guest that has this volume. An error says why there is none.
    pub fn place(&self, vol: &str) -> Result<usize, String> {
        match &self.find(vol).ok_or(GONE)?.state {
            State::Open {
                next: Some(Next::Closed(why)),
                ..
            } => Err(why.clone()),
            State::Open { place, .. } => Ok(*place),
            State::Closed(why) => Err(why
                .clone()
                .unwrap_or_else(|| String::from("The stick is closed."))),
            State::Ejected => Err(EJECTED.into()),
            State::GivenUp => Err(GIVEN_UP.into()),
        }
    }

    /// Starts an eject. Returns the place of the guest that has to save the stick, or `None` when
    /// nobody opened it.
    pub fn eject(&mut self, vol: &str) -> Result<Option<usize>, String> {
        let stick = self.find_mut(vol)?;
        match &mut stick.state {
            State::Open { next: Some(_), .. } => Err(ENDS.into()),
            State::Open { place, next } => {
                *next = Some(Next::Ejected);
                Ok(Some(*place))
            }
            State::Closed(_) | State::GivenUp => {
                stick.state = State::Ejected;
                Ok(None)
            }
            State::Ejected => Ok(None),
        }
    }

    /// The guest did not take the eject, so the stick stays open.
    pub fn keep_open(&mut self, place: usize) {
        self.set_next(place, None);
    }

    /// CranOS ends the guest at this place, because it cannot use the stick. A person can open the
    /// stick again.
    pub fn close(&mut self, place: usize, why: &str) {
        self.set_next(place, Some(Next::Closed(why.into())));
    }

    fn set_next(&mut self, place: usize, to: Option<Next>) {
        for stick in &mut self.sticks {
            if let State::Open { place: here, next } = &mut stick.state
                && *here == place
            {
                *next = to;
                break;
            }
        }
    }

    /// The guest at this place is gone. Returns a text for the person when nobody asked for it.
    pub fn ended(&mut self, place: usize, end: End) -> Option<String> {
        let number = self.places.get_mut(place)?.take()?;
        // The person pulled the stick out before.
        let stick = self
            .sticks
            .iter_mut()
            .find(|stick| stick.number == number)?;
        let next = match &mut stick.state {
            State::Open { next, .. } => next.take(),
            _ => None,
        };
        match end {
            End::NotStarted(why) => {
                stick.state = State::Closed(Some(why));
                None
            }
            End::Ran if next.is_some() => {
                stick.state = match next {
                    Some(Next::Closed(why)) => State::Closed(Some(why)),
                    _ => State::Ejected,
                };
                None
            }
            End::Ran if stick.crashed => {
                let mut msg = String::with_capacity(64 + GIVEN_UP.len());
                stick.write_title_into(&mut msg);
                msg.push_str(" is closed. ");
                msg.push_str(GIVEN_UP);
                stick.state = State::GivenUp;
                Some(msg)
            }
            End::Ran => {
                stick.crashed = true;
                let mut why = String::with_capacity(96);
                why.push_str("The file service of ");
                stick.write_title_into(&mut why);
                why.push_str(" ended. Open the stick again to try once more.");
                stick.state = State::Closed(Some(why.clone()));
                Some(why)
            }
        }
    }

    /// The places of the guests that must end now, because their stick is gone or cannot be used.
    pub fn unwanted(&self) -> impl Iterator<Item = usize> {
        self.places
            .iter()
            .enumerate()
            .filter_map(|(place, number)| {
                let stick = self
                    .sticks
                    .iter()
                    .find(|stick| Some(stick.number) == *number);
                let wanted = stick.is_some_and(|stick| {
                    !matches!(
                        stick.state,
                        State::Open {
                            next: Some(Next::Closed(_)),
                            ..
                        }
                    )
                });
                (number.is_some() && !wanted).then_some(place)
            })
    }

    /// Returns true without a stick and without a guest.
    pub fn is_empty(&self) -> bool {
        self.sticks.is_empty() && self.places.iter().all(Option::is_none)
    }
}

impl Stick {
    fn has(&self, vol: &str) -> bool {
        self.volumes.iter().any(|named| named.name == vol)
    }

    /// Appends the formatted combined title of all volumes directly into `out`.
    pub fn write_title_into(&self, out: &mut String) {
        let len = self.volumes.len();
        if len == 0 {
            return;
        }
        if len == 1 {
            out.push_str(&self.volumes[0].title);
            return;
        }
        out.push_str(&self.volumes[0].title);
        for named in &self.volumes[1..len - 1] {
            out.push_str(", ");
            out.push_str(&named.title);
        }
        out.push_str(" and ");
        out.push_str(&self.volumes[len - 1].title);
    }

    /// The names of all volumes, because they leave the computer together.
    pub fn title(&self) -> String {
        let cap: usize = self.volumes.iter().map(|n| n.title.len() + 5).sum();
        let mut out = String::with_capacity(cap);
        self.write_title_into(&mut out);
        out
    }

    /// Appends the read-only reason for `vol` directly into `out`, returning `false` if absent.
    pub fn read_only_into(&self, vol: &str, out: &mut String) -> bool {
        let Some(named) = self.volumes.iter().find(|named| named.name == vol) else {
            return false;
        };
        out.push_str("CranOS cannot change files on ");
        out.push_str(&named.title);
        out.push_str(" yet. You can copy files from it.");
        true
    }

    /// Reason why nobody can change files on this volume.
    pub fn read_only(&self, vol: &str) -> Option<String> {
        let mut out = String::with_capacity(80);
        self.read_only_into(vol, &mut out).then_some(out)
    }
}

fn matches_suffixed_title(candidate: &str, base: &str, suffix: usize) -> bool {
    if suffix == 0 {
        return candidate == base;
    }
    let Some(rest) = candidate.strip_prefix(base) else {
        return false;
    };
    let Some(rest) = rest.strip_prefix(" (") else {
        return false;
    };
    let Some(digits) = rest.strip_suffix(')') else {
        return false;
    };
    let mut buf = [0u8; 20];
    let s = format_usize_buf(suffix, &mut buf);
    digits == s
}

fn format_usize_buf(mut n: usize, buf: &mut [u8; 20]) -> &str {
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    core::str::from_utf8(&buf[pos..]).unwrap_or("0")
}

fn push_usize(out: &mut String, n: usize) {
    let mut buf = [0u8; 20];
    out.push_str(format_usize_buf(n, &mut buf));
}

// A size as it is printed on a stick, like `16 GB`.
fn write_size_text_into(bytes: u64, out: &mut String) {
    let units = [
        (1_000_000_000_000u64, " TB"),
        (1_000_000_000u64, " GB"),
        (1_000_000u64, " MB"),
    ];
    let (unit, suffix) = units
        .into_iter()
        .find(|(unit, _)| bytes >= *unit)
        .unwrap_or((1_000, " KB"));
    let mut n = bytes.saturating_add(unit / 2) / unit;
    let mut buf = [0u8; 20];
    let mut pos = buf.len();
    loop {
        pos -= 1;
        buf[pos] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    if let Ok(s) = core::str::from_utf8(&buf[pos..]) {
        out.push_str(s);
    }
    out.push_str(suffix);
}
