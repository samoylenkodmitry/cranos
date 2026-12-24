//! The USB sticks of a person, from the plug to the pull.
//!
//! Each stick has a storage guest of its own. The guest starts when somebody opens a volume of the
//! stick, so a stick that nobody opens costs nothing. The names of the volumes never come back in one
//! session of CranOS. A request to a stick that is gone cannot reach the next one.
use crate::stick::Volume;
use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

/// So many sticks can be open at the same time.
pub const OPEN: usize = 4;
/// Start of the name of a volume, like `usb1`.
pub const PREFIX: &str = "usb";

const FULL: &str = "Four USB sticks are open already. Eject one of them first.";
const EJECTED: &str = "This stick is ejected. Pull it out and plug it in again to open it.";
const GIVEN_UP: &str = "The file service of this stick ended two times. Pull the stick out and plug it in again.";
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
    /// Nobody opened the stick yet, or its guest could not start. The text says why.
    Closed(Option<String>),
    /// The guest at this place has the stick or starts for it. `next` says what the stick is after
    /// the end of the guest, when CranOS or the person ends it.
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
    /// The guest of this stick ended by itself before.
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
    /// The disks behind the guests. A guest can still end when its stick is gone.
    places: [Option<usize>; OPEN],
    last_name: usize,
}

/// Returns true for the name of a volume on a stick.
pub fn is_stick(vol: &str) -> bool {
    vol.strip_prefix(PREFIX).is_some_and(|number| !number.is_empty() && number.bytes().all(|b| b.is_ascii_digit()))
}

impl Sticks {
    pub const fn new() -> Self {
        Self { sticks: Vec::new(), places: [None; OPEN], last_name: 0 }
    }

    /// Compares the sticks with the disks that are there now. Returns the numbers of the disks that
    /// are gone.
    pub fn keep(&mut self, there: impl Fn(usize) -> bool) -> Vec<usize> {
        let gone = self.sticks.iter().map(|stick| stick.number).filter(|number| !there(*number)).collect();
        self.sticks.retain(|stick| there(stick.number));
        gone
    }

    /// Adds a stick after the look at it. A stick without a volume has no row.
    pub fn add(&mut self, number: usize, volumes: Vec<Volume>) -> &Stick {
        let mut named: Vec<Named> = Vec::new();
        for volume in volumes {
            self.last_name += 1;
            let label = volume.label.trim();
            let label = if label.is_empty() { format!("USB Stick {}", size_text(volume.len)) } else { label.into() };
            let taken = |title: &str| {
                let others = self.sticks.iter().flat_map(|stick| &stick.volumes);
                others.chain(&named).any(|other| other.title == title)
            };
            let mut title = label.clone();
            let mut next = 2;
            while taken(&title) {
                title = format!("{label} ({next})");
                next += 1;
            }
            named.push(Named { name: format!("{PREFIX}{}", self.last_name), title, volume });
        }
        self.sticks.push(Stick { number, volumes: named, state: State::Closed(None), crashed: false });
        &self.sticks[self.sticks.len() - 1]
    }

    /// Returns the stick with this volume.
    pub fn find(&self, vol: &str) -> Option<&Stick> {
        self.sticks.iter().find(|stick| stick.has(vol))
    }

    fn find_mut(&mut self, vol: &str) -> Result<&mut Stick, String> {
        self.sticks.iter_mut().find(|stick| stick.has(vol)).ok_or_else(|| GONE.into())
    }

    /// The volumes that a person can open, in the order of their names.
    pub fn rows(&self) -> Vec<Row> {
        let mut rows = Vec::new();
        for stick in self.sticks.iter().filter(|stick| stick.state != State::Ejected) {
            let open = matches!(stick.state, State::Open { .. });
            let ends = matches!(stick.state, State::Open { next: Some(_), .. });
            for named in &stick.volumes {
                rows.push(Row { vol: named.name.clone(), title: named.title.clone(), open, ends });
            }
        }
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
            State::Open { next: Some(Next::Closed(why)), .. } => Err(why.clone()),
            State::Open { place, .. } => Ok(*place),
            State::Closed(why) => Err(why.clone().unwrap_or_else(|| "The stick is closed.".into())),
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
                *next = to.clone();
            }
        }
    }

    /// The guest at this place is gone. Returns a text for the person when nobody asked for it.
    pub fn ended(&mut self, place: usize, end: End) -> Option<String> {
        let number = self.places.get_mut(place)?.take()?;
        // The person pulled the stick out before.
        let stick = self.sticks.iter_mut().find(|stick| stick.number == number)?;
        let next = match &mut stick.state {
            State::Open { next, .. } => next.take(),
            _ => None,
        };
        let title = stick.title();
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
                stick.state = State::GivenUp;
                Some(format!("{title} is closed. {GIVEN_UP}"))
            }
            End::Ran => {
                stick.crashed = true;
                let why = format!("The file service of {title} ended. Open the stick again to try once more.");
                stick.state = State::Closed(Some(why.clone()));
                Some(why)
            }
        }
    }

    /// The places of the guests that must end now, because their stick is gone or cannot be used.
    pub fn unwanted(&self) -> impl Iterator<Item = usize> {
        self.places.iter().enumerate().filter_map(|(place, number)| {
            let stick = self.sticks.iter().find(|stick| Some(stick.number) == *number);
            let wanted = stick.is_some_and(|stick| !matches!(stick.state, State::Open { next: Some(Next::Closed(_)), .. }));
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

    /// The names of all volumes, because they leave the computer together.
    pub fn title(&self) -> String {
        let titles: Vec<&str> = self.volumes.iter().map(|named| named.title.as_str()).collect();
        match titles.as_slice() {
            [first @ .., last] if !first.is_empty() => format!("{} and {last}", first.join(", ")),
            _ => titles.concat(),
        }
    }

    /// Reason why nobody can change files on this volume.
    pub fn read_only(&self, vol: &str) -> Option<String> {
        let title = &self.volumes.iter().find(|named| named.name == vol)?.title;
        Some(format!("CranOS cannot change files on {title} yet. You can copy files from it."))
    }
}

/// A size as it is printed on a stick, like `16 GB`.
fn size_text(bytes: u64) -> String {
    let units = [(1_000_000_000_000, "TB"), (1_000_000_000, "GB"), (1_000_000, "MB")];
    let (unit, name) = units.into_iter().find(|(unit, _)| bytes >= *unit).unwrap_or((1_000, "KB"));
    format!("{} {name}", bytes.saturating_add(unit / 2) / unit)
}
