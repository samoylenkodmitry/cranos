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
    /// Maker and product, as the stick says it.
    pub product: String,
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
    pub fn add(&mut self, number: usize, product: &str, volumes: Vec<Volume>) -> &Stick {
        let volumes = volumes
            .into_iter()
            .map(|volume| {
                self.last_name += 1;
                Named { name: format!("{PREFIX}{}", self.last_name), volume }
            })
            .collect();
        let product = product.split_whitespace().collect::<Vec<_>>().join(" ");
        self.sticks.push(Stick { number, product, volumes, state: State::Closed(None), crashed: false });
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
                rows.push(Row { vol: named.name.clone(), title: stick.title(named), open, ends });
            }
        }
        let titles: Vec<String> = rows.iter().map(|row| row.title.clone()).collect();
        for row in &mut rows {
            if titles.iter().filter(|title| **title == row.title).count() > 1 {
                // The number stays the same when another stick goes away.
                row.title = format!("{} ({})", row.title, row.vol.trim_start_matches(PREFIX));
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
        let title = stick.product_title();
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

    fn product_title(&self) -> String {
        match self.volumes.as_slice() {
            [only] => self.title(only),
            _ if self.product.is_empty() => "the USB stick".into(),
            _ => self.product.clone(),
        }
    }

    /// A person knows a stick by the name of its volume. Many sticks have none.
    fn title(&self, named: &Named) -> String {
        if !named.volume.label.is_empty() {
            named.volume.label.clone()
        } else if self.product.is_empty() {
            "USB Stick".into()
        } else {
            self.product.clone()
        }
    }
}
