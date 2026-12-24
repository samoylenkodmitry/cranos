//! The programs that come back at the next start: the list for one start, the order of the starts and
//! the places of the windows.
//!
//! The end of a session writes the list. The next start empties it on the disk before the first
//! program opens, so a crash at the start does not repeat. An entry names the copy of the memory by its
//! number in the store. A program that somebody used after the list was written has another copy or
//! none, so an old list never brings an old state back.

use alloc::collections::VecDeque;
use alloc::format;
use alloc::string::{String, ToString};
use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;
use crate::system_config::BootApp;

const MAGIC: &str = "CRNOPEN 1";
pub const MAX_FILE: usize = 64 * 1024;
const MAX_ITEMS: usize = 64;
const MAX_PLACES: usize = 16;
const MAX_TEXT: usize = 300;
const MAX_NOTES: usize = 16;
const SECOND: u64 = 1_000_000_000;
/// The next program starts after this time, also when the last one shows no window yet.
pub const TURN_NS: u64 = 5 * SECOND;
/// A window that opens later gets its usual place.
pub const PLACE_NS: u64 = 60 * SECOND;
/// The time for the old run of a program to end after a cancelled shutdown.
pub const END_NS: u64 = 40 * SECOND;
/// The time for the disk with the saved memory to come.
pub const DISK_NS: u64 = 60 * SECOND;

/// The place of a window on the desktop.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Place {
    pub title: String,
    pub x: f32,
    pub y: f32,
    pub w: f32,
    pub h: f32,
    pub maximized: bool,
    pub minimized: bool,
    /// Only a window of the desktop has another one than the first.
    pub workspace: u8,
    /// The place of the common window of the guests, for a program without own windows.
    pub common: bool,
}

/// The memory with which a program starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Memory {
    /// As after a click on its icon.
    Usual,
    /// Only from the copy with this number in the store.
    Copy(u64),
    New,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Item {
    pub app: BootApp,
    pub label: String,
    /// The program runs without its saved home.
    pub temporary: bool,
    pub memory: Memory,
    pub places: Vec<Place>,
}

impl Item {
    /// A program that opens at each start.
    pub fn usual(app: BootApp) -> Self {
        Self { app, label: String::new(), temporary: false, memory: Memory::Usual, places: Vec::new() }
    }
}

/// One line without control characters.
fn line(text: &str) -> String {
    text.chars().filter(|c| !c.is_control()).take(MAX_TEXT).collect()
}

/// `notes`: what the person must read after the start, because the computer turned off too early.
pub fn encode(items: &[Item], notes: &[String]) -> Vec<u8> {
    let mut out = format!("{MAGIC}\n");
    for note in notes.iter().take(MAX_NOTES) {
        out += &format!("note={}\n", line(note));
    }
    for item in items.iter().take(MAX_ITEMS) {
        let Ok(app) = item.app.encode() else { continue };
        let memory = match item.memory {
            Memory::Usual => "usual".to_string(),
            Memory::Copy(number) => number.to_string(),
            Memory::New => "new".to_string(),
        };
        out += &format!("program={app}\nlabel={}\n", line(&item.label));
        out += &format!("temporary={}\nmemory={memory}\n", u8::from(item.temporary));
        for place in item.places.iter().take(MAX_PLACES) {
            let Place { x, y, w, h, .. } = *place;
            let state = [(place.maximized, 'm'), (place.minimized, 'd'), (place.workspace == 1, '2'), (place.common, 'c')];
            let state: String = state.iter().filter(|(is, _)| *is).map(|(_, letter)| *letter).collect();
            out += &format!(
                "window={},{},{},{},{state},{}\n",
                x as i32, y as i32, w as i32, h as i32, line(&place.title)
            );
        }
    }
    let sum = crc32_ieee(out.as_bytes());
    out += &format!("end={sum:08x}\n");
    out.into_bytes()
}

/// `None`: a write broke off, or another version of CranOS wrote the file.
pub fn decode(file: &[u8]) -> Option<(Vec<Item>, Vec<String>)> {
    let text = core::str::from_utf8(file).ok()?;
    let (body, end) = text.split_at_checked(text.rfind("end=")?)?;
    if end != format!("end={:08x}\n", crc32_ieee(body.as_bytes())) {
        return None;
    }
    let mut lines = body.lines();
    if lines.next() != Some(MAGIC) {
        return None;
    }
    let (mut items, mut notes): (Vec<Item>, Vec<String>) = Default::default();
    for line in lines {
        let (key, value) = line.split_once('=')?;
        if key == "program" {
            items.push(Item::usual(BootApp::parse(value).ok()?));
            continue;
        }
        if key == "note" {
            notes.push(value.into());
            continue;
        }
        let item = items.last_mut()?;
        match key {
            "label" => item.label = value.into(),
            "temporary" => item.temporary = value == "1",
            "memory" => {
                item.memory = match value {
                    "usual" => Memory::Usual,
                    "new" => Memory::New,
                    number => Memory::Copy(number.parse().ok()?),
                }
            }
            "window" => item.places.push(place(value)?),
            _ => {}
        }
    }
    Some((items, notes))
}

fn place(text: &str) -> Option<Place> {
    let mut parts = text.splitn(6, ',');
    let mut number = || Some(parts.next()?.parse::<i32>().ok()? as f32);
    let (x, y, w, h) = (number()?, number()?, number()?, number()?);
    let state = parts.next()?;
    let title = parts.next()?.into();
    let has = |letter| state.contains(letter);
    let (maximized, minimized, workspace, common) = (has('m'), has('d'), u8::from(has('2')), has('c'));
    Some(Place { title, x, y, w, h, maximized, minimized, workspace, common })
}

/// One program of a session that ends.
#[derive(Clone, Debug)]
pub struct Open {
    /// The number of its guest. `None`: it has no memory of its own.
    pub guest: Option<u64>,
    /// The name of its memory in the store.
    pub key: String,
    pub item: Item,
    /// The number of its newest copy at the start of the end. A crash can leave this one behind.
    pub before: Option<u64>,
    /// It got the order to save its memory.
    pub saves: bool,
}

/// What still stands between the closed programs and the last eject.
#[derive(Clone, Debug, PartialEq)]
pub enum Gate {
    /// The memory of these programs is not on the disk.
    Lost(Vec<String>),
    /// The caller gives this list to the disk and calls [`Plan::writes`].
    Write(Vec<Item>),
    /// The disk works on the list. The caller calls [`Plan::written`] with the result of this write.
    Writing(u64),
    Unlisted,
    Open,
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
enum Written {
    #[default]
    NotYet,
    Soon(u64),
    Yes,
    Failed,
    /// The person goes on without the list.
    Without,
}

/// The programs that come back at the next start.
#[derive(Debug, Default)]
pub struct Plan {
    programs: Vec<Open>,
    accepts_loss: bool,
    written: Written,
}

impl Plan {
    pub fn new(programs: Vec<Open>) -> Self {
        Self { programs, ..Self::default() }
    }

    pub fn has(&self, guest: u64) -> bool {
        self.programs.iter().any(|program| program.guest == Some(guest))
    }

    /// The guest got an order. Only a program that saves its memory comes back with it.
    pub fn ends(&mut self, guest: u64, saves: bool) {
        self.programs.iter_mut().filter(|p| p.guest == Some(guest)).for_each(|p| p.saves = saves);
    }

    /// The names of the copies in the store that no other copy may remove.
    pub fn keys(&self) -> Vec<String> {
        self.programs.iter().filter(|program| program.saves).map(|program| program.key.clone()).collect()
    }

    /// `copy`: the number of the newest copy that is on the disk.
    pub fn gate(&self, copy: impl Fn(&str) -> Option<u64>) -> Gate {
        let number = |program: &Open| copy(&program.key).filter(|number| Some(*number) != program.before);
        let lost: Vec<String> = self
            .programs
            .iter()
            .filter(|program| program.saves && number(program).is_none())
            .map(|program| program.item.label.clone())
            .collect();
        match self.written {
            _ if !lost.is_empty() && !self.accepts_loss => Gate::Lost(lost),
            Written::NotYet => Gate::Write(
                self.programs
                    .iter()
                    .map(|program| match number(program).filter(|_| program.saves) {
                        Some(number) => Item { memory: Memory::Copy(number), ..program.item.clone() },
                        None => program.item.clone(),
                    })
                    .collect(),
            ),
            Written::Soon(number) => Gate::Writing(number),
            Written::Failed => Gate::Unlisted,
            Written::Yes | Written::Without => Gate::Open,
        }
    }

    /// The number of the write. `None`: the disk takes no more writes.
    pub fn writes(&mut self, number: Option<u64>) {
        self.written = number.map_or(Written::Failed, Written::Soon);
    }

    pub fn written(&mut self, ok: bool) {
        self.written = if ok { Written::Yes } else { Written::Failed };
    }

    /// The disk can have the list of this plan.
    pub fn has_written(&self) -> bool {
        self.written != Written::NotYet
    }

    /// The person accepts the loss on the panel.
    pub fn go_without(&mut self) {
        match self.written {
            Written::Failed => self.written = Written::Without,
            _ => self.accepts_loss = true,
        }
    }

    /// The programs that a cancelled shutdown closed without a question.
    pub fn back(self) -> impl Iterator<Item = Item> {
        let closed = self.programs.into_iter().filter(|program| program.saves);
        closed.map(|program| Item { memory: Memory::Usual, ..program.item })
    }
}

/// What happens to a program when the computer saves and turns off.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Fate {
    Returns,
    /// CranOS cannot keep its memory.
    New,
    /// CranOS cannot start it again.
    Ends,
}

/// The names in one sentence.
fn names(list: &[&str]) -> String {
    match list {
        [] => String::new(),
        [one] => one.to_string(),
        [first @ .., last] => format!("{} and {last}", first.join(", ")),
    }
}

/// The lines below the question. The first one is always true.
pub fn promise(programs: &[(String, Fate)]) -> Vec<String> {
    let of = |fate| programs.iter().filter(|p| p.1 == fate).map(|p| p.0.as_str()).collect::<Vec<_>>();
    let mut lines = alloc::vec!["Open programs come back at the next start.".to_string()];
    let (new, ends) = (of(Fate::New), of(Fate::Ends));
    if !new.is_empty() {
        let (their, they) = match new.len() {
            1 => ("its", "It asks you to save first and starts new."),
            _ => ("their", "They ask you to save first and start new."),
        };
        lines.push(format!("{} cannot keep {their} memory. {they}", names(&new)));
    }
    if !ends.is_empty() {
        let (ask, come) = if ends.len() == 1 { ("asks", "It does") } else { ("ask", "They do") };
        lines.push(format!("{} {ask} you to save first. {come} not come back.", names(&ends)));
    }
    lines
}

/// What the store says about the memory of a program.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Store {
    /// It can still open.
    Opens,
    /// Its disk is not there.
    Missing,
    /// The number of the copy of this program.
    Open(Option<u64>),
}

#[derive(Clone, Debug, PartialEq)]
pub enum Step {
    Open(Item),
    /// The disk with the memory of this program is missing. A new start would make the memory
    /// worthless, so the person decides.
    Ask(Item),
    /// Somebody used the program after the list was written.
    Leave(Item),
}

/// The state of the desktop for one pass.
#[derive(Clone, Copy, Debug)]
pub struct Now {
    pub ns: u64,
    pub store: Store,
    /// The next program still runs from before.
    pub runs: bool,
    /// The last opened program shows a window, or it has ended.
    pub settled: bool,
}

/// Opens the programs one after the other, so the last one is in front.
#[derive(Debug, Default)]
pub struct Queue {
    items: VecDeque<Item>,
    opened_ns: Option<u64>,
    /// The time from which the next program waits for its disk or for the end of its old run.
    since_ns: Option<u64>,
}

impl Queue {
    pub const fn new() -> Self {
        Self { items: VecDeque::new(), opened_ns: None, since_ns: None }
    }

    pub fn add(&mut self, item: Item) {
        if !self.has(&item.app) {
            self.items.push_back(item);
        }
    }

    pub fn has(&self, app: &BootApp) -> bool {
        self.items.iter().any(|item| item.app == *app)
    }

    pub fn next(&self) -> Option<&Item> {
        self.items.front()
    }

    pub fn is_empty(&self) -> bool {
        self.items.is_empty()
    }

    /// The step for the next program. A program that waits for something stays at the front.
    pub fn poll(&mut self, now: Now) -> Option<Step> {
        let turn = self.opened_ns.is_none_or(|at| now.settled || now.ns.saturating_sub(at) >= TURN_NS);
        let item = self.items.front().filter(|_| turn)?;
        let waited = now.ns.saturating_sub(*self.since_ns.get_or_insert(now.ns));
        let step = match (item.memory, now.store) {
            _ if now.runs && waited < END_NS => return None,
            _ if now.runs => Step::Leave,
            (Memory::Copy(_), Store::Opens) if waited < DISK_NS => return None,
            (Memory::Copy(_), Store::Opens | Store::Missing) => Step::Ask,
            (Memory::Copy(own), Store::Open(number)) if number != Some(own) => Step::Leave,
            _ => Step::Open,
        };
        self.since_ns = None;
        let step = step(self.items.pop_front()?);
        if matches!(step, Step::Open(_)) {
            self.opened_ns = Some(now.ns);
        }
        Some(step)
    }

    /// The program cannot start yet, for example without a network. The others go first.
    pub fn later(&mut self, item: Item) {
        self.items.push_back(item);
        self.opened_ns = None;
    }
}

/// The places for the windows of the programs that come back.
#[derive(Debug, Default)]
pub struct Places(Vec<(String, u64, Vec<Place>)>);

impl Places {
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// No window waits for a place. A window that never opened loses it after some time.
    pub fn is_empty(&mut self, now: u64) -> bool {
        self.0.retain(|(_, until, places)| *until > now && !places.is_empty());
        self.0.is_empty()
    }

    pub fn expect(&mut self, program: &str, places: Vec<Place>, now: u64) {
        self.0.retain(|(name, ..)| name != program);
        if !places.is_empty() {
            self.0.push((program.into(), now.saturating_add(PLACE_NS), places));
        }
    }

    /// The place for a new window. The title decides between several windows. A window that a person
    /// cannot resize is often a picture at the start of a program, so it needs its own title.
    pub fn take(&mut self, program: &str, title: &str, resizable: bool, now: u64) -> Option<Place> {
        if self.is_empty(now) {
            return None;
        }
        let (.., places) = self.0.iter_mut().find(|(name, ..)| name == program)?;
        let own = places.iter().position(|place| place.title == title);
        Some(places.remove(own.or(resizable.then_some(0))?))
    }
}

impl Place {
    /// Moves the place into a work area of this size, because the display can be another one.
    pub fn into_area(mut self, (w, h): (f32, f32)) -> Self {
        self.w = self.w.min(w);
        self.h = self.h.min(h);
        self.x = self.x.min(w - self.w).max(0.0);
        self.y = self.y.min(h - self.h).max(0.0);
        self
    }
}
