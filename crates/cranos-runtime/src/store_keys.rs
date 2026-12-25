//! The main keys of the saved memory, and the file that keeps them on a computer with a password.
//!
//! Without a password the memory of the programs lies open. The firmware of the computer keeps the key of the
//! started systems, see [`cranos_boot_info::board_key`]. The first password takes this key away.
//!
//! With a password two random main keys close the keys of all copies, see [`crate::sealed`]. One is for the programs. The other
//! one is for the started systems, for example Windows. The password opens the main keys: PBKDF2 with a salt of
//! its own gives a key, and this key closes them with AES-256-GCM. So a change of the password writes one small
//! file and no copy.
//!
//! The file `STORE.KEY` has a copy `STORE.BAK`. Each file ends with a hash of its whole contents. A file with a
//! wrong hash counts as missing, and the other one opens. CranOS writes one file after the other with a flush
//! behind each. It begins with the file that it did not read, so a power cut always leaves a good one. While
//! CranOS changes the password, both files have a door for the old and for the new password:
//!
//! 1. Both files get the door for the new password beside the old one.
//! 2. `LOCK.KEY` changes. Its copy holds the old state for this time and changes after it.
//! 3. Both files lose what the new state does not need. The next unlock does this after a power cut.
//!
//! After a removal of the password the key of the programs lies open in the file, so the kept programs still open.
//! A key that lay open closes no new copy after the next password. A key of the systems never lies open, because
//! CranOS can prepare a system again.
//!
//! A door that the present password does not open can hold the keys of kept programs. It stays.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use sha2::{Digest, Sha256};

use crate::lock::{self, Derive, File, Protection, Typed};
use crate::sealed::{self, Key, MainKey, Random, Sealed};
use crate::win_snapshot::{BinReader, BinWriter};

pub type Id = [u8; 16];

const MAGIC: &[u8; 8] = b"CRANKEY1";
const SUM: usize = 32;
/// A longer file is not from CranOS.
pub const MAX_FILE: usize = 64 * 1024;
/// The start of the text that belongs to a closed main key.
const LABEL: &[u8] = b"CranOS main key behind a password";
const UNREADABLE: &str = "CranOS cannot read the file EFI/cranos/STORE.KEY";
const UNFIT: &str = "the file EFI/cranos/STORE.KEY does not fit the password";
const NOT_WRITTEN: &str = "the boot disk took no key for the saved memory";
const BUSY: &str = "the keys are on their way to the disk";
const LOCKED: &str = "this computer is locked";
const NO_BOARD_KEY: &str = "the firmware keeps no key";

/// The copies that a main key closes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Programs,
    Systems,
}

impl Kind {
    const ALL: [Self; 2] = [Self::Programs, Self::Systems];

    /// The number in the file. `lay_open`: this key was on the disk without a password one time.
    fn code(self, lay_open: bool) -> u8 {
        self as u8 | u8::from(lay_open) << 1
    }

    fn from_code(code: u8) -> Option<(Self, bool)> {
        let kind = *Self::ALL.get(usize::from(code & 1))?;
        (code < 4).then_some((kind, code & 2 != 0))
    }
}

/// The files in the folder `EFI/cranos` that belong together.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Name {
    StoreKey,
    StoreCopy,
    LockKey,
    LockCopy,
}

impl Name {
    pub fn text(self) -> &'static str {
        match self {
            Self::StoreKey => "STORE.KEY",
            Self::StoreCopy => "STORE.BAK",
            Self::LockKey => "LOCK.KEY",
            Self::LockCopy => "LOCK.BAK",
        }
    }
}

/// A file and its new contents.
pub type Write = (Name, Vec<u8>);

/// The disk and the firmware during a change of the password.
pub trait Outside {
    /// Replaces one file and nothing else. It returns after a flush.
    fn write(&mut self, name: Name, data: &[u8]) -> Result<(), String>;
    /// The firmware gives this key to nobody any more.
    fn retire(&mut self, board: &Id) -> Result<(), String>;
}

/// A main key that a password closes.
#[derive(Clone, PartialEq, Eq)]
struct ClosedKey {
    kind: Kind,
    lay_open: bool,
    id: Id,
    closed: [u8; 48],
}

/// One password that opens main keys.
#[derive(Clone, PartialEq, Eq)]
struct Door {
    /// The number of the `LOCK.KEY` with this password, see [`lock::Key::id`].
    lock: Id,
    salt: [u8; 16],
    rounds: u32,
    keys: Vec<ClosedKey>,
}

/// The contents of the file.
#[derive(Clone, Default)]
struct Table {
    /// The keys of the programs that need no password.
    open: Vec<Arc<MainKey>>,
    doors: Vec<Door>,
}

/// An opened main key.
struct Main {
    kind: Kind,
    lay_open: bool,
    key: Arc<MainKey>,
}

/// The second PBKDF2 for a password that a person typed.
struct Attempt {
    number: u64,
    door: Door,
    /// The lock took the password.
    right: bool,
    key: Option<Key>,
}

/// New contents on their way to the disk.
struct Coming {
    table: Table,
    fresh: Vec<Main>,
    writes: usize,
    /// The number of writes until the first file has the new contents.
    first: usize,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum State {
    /// The keys need the password of a person.
    Locked,
    /// The person typed the password, and a processor works on the keys.
    Opening,
    /// The keys are here, or CranOS knows why they are not.
    Ready,
}

/// The answer to the question for the key of a copy.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Found<T> {
    Key(T),
    /// The key comes with the password of a person.
    Later,
    /// The disk did not give the file. After a restart it can work.
    Unreadable,
    /// This computer has no such key.
    Nothing,
}

/// Why a copy does not open.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Closed {
    /// See [`Found::Later`].
    Later,
    /// See [`Found::Unreadable`].
    Unreadable,
    /// See [`Found::Nothing`].
    NoKey,
    /// Somebody or a fault changed the copy.
    Damaged,
}

impl Closed {
    pub fn text(self) -> &'static str {
        match self {
            Self::Later => "its key needs the password",
            Self::Unreadable => UNREADABLE,
            Self::NoKey => "this computer has no key for it",
            Self::Damaged => "its head is damaged",
        }
    }
}

/// What lies readable beside a closed key. Without the password nobody can change it. A person can know a key that
/// lay open, so this person must not make CranOS use it for new copies.
struct Label {
    text: Vec<u8>,
    /// The same text always closes the same key, because one number belongs to one key. Another text has another
    /// nonce. Each door has a salt of its own.
    nonce: [u8; 12],
}

impl Label {
    fn new(kind: Kind, lay_open: bool, id: &Id) -> Self {
        let text = [LABEL, &[kind.code(lay_open)], id].concat();
        let hash = Sha256::digest(&text);
        Self { nonce: core::array::from_fn(|at| hash[at]), text }
    }
}

impl ClosedKey {
    fn new(main: &Main, door: &Key) -> Self {
        let Main { kind, lay_open, key } = main;
        let label = Label::new(*kind, *lay_open, &key.id);
        let closed = door.wrap(&key.key, &label.nonce, &[&label.text]);
        Self { kind: *kind, lay_open: *lay_open, id: key.id, closed }
    }

    fn open(&self, door: &Key) -> Option<MainKey> {
        let label = Label::new(self.kind, self.lay_open, &self.id);
        let key = door.unwrap(&self.closed, &label.nonce, &[&label.text])?;
        Some(MainKey { id: self.id, key })
    }
}

impl Door {
    fn new(lock: Id, salt: [u8; 16], rounds: u32) -> Self {
        Self { lock, salt, rounds, keys: Vec::new() }
    }

    fn fill(&mut self, key: &Key, all: &[&Main]) {
        self.keys = all.iter().map(|main| ClosedKey::new(main, key)).collect();
    }
}

impl Table {
    fn encode(&self) -> Vec<u8> {
        let mut out = BinWriter::with_capacity(1024);
        out.put_raw(MAGIC);
        out.put_u16(self.open.len() as u16);
        for main in &self.open {
            out.put_raw(&main.id);
            out.put_raw(main.key.bytes());
        }
        out.put_u16(self.doors.len() as u16);
        for door in &self.doors {
            out.put_raw(&door.lock);
            out.put_raw(&door.salt);
            out.put_u32(door.rounds);
            out.put_u16(door.keys.len() as u16);
            for closed in &door.keys {
                out.put_u8(closed.kind.code(closed.lay_open));
                out.put_raw(&closed.id);
                out.put_raw(&closed.closed);
            }
        }
        let mut out = out.into_vec();
        let sum = Sha256::digest(&out);
        out.extend_from_slice(&sum);
        out
    }

    fn decode(file: &[u8]) -> Option<Self> {
        let (body, sum) = file.split_at_checked(file.len().checked_sub(SUM)?)?;
        if file.len() > MAX_FILE || Sha256::digest(body)[..] != *sum {
            return None;
        }
        Self::read(body.strip_prefix(MAGIC)?).ok()
    }

    fn read(body: &[u8]) -> Result<Self, &'static str> {
        let mut reader = BinReader::new(body);
        let mut table = Self::default();
        for _ in 0..reader.take_u16()? {
            let id = reader.take_array()?;
            table.open.push(Arc::new(MainKey { id, key: Key::take(&mut reader.take_array()?) }));
        }
        for _ in 0..reader.take_u16()? {
            let mut door = Door::new(reader.take_array()?, reader.take_array()?, reader.take_u32()?);
            if !lock::ROUNDS.contains(&door.rounds) {
                return Err("a cost of hours");
            }
            for _ in 0..reader.take_u16()? {
                let (kind, lay_open) = Kind::from_code(reader.take_u8()?).ok_or("an unknown key")?;
                door.keys.push(ClosedKey { kind, lay_open, id: reader.take_array()?, closed: reader.take_array()? });
            }
            table.doors.push(door);
        }
        reader.finish()?;
        Ok(table)
    }

    /// Adds a door or takes the place of the door with the same lock.
    fn put(&mut self, door: Door) {
        match self.doors.iter_mut().find(|other| other.lock == door.lock) {
            Some(other) => *other = door,
            None => self.doors.push(door),
        }
    }

    fn lies_open(&self, id: &Id) -> bool {
        self.open.iter().any(|main| main.id == *id)
    }

    /// Leaves out what the present state does not need: other doors to keys that are `known`, and keys without a
    /// password on a computer with one. `lock`: the present password. The keys behind another password stay.
    fn tidy(&self, lock: Option<Id>, known: impl Fn(&Id) -> bool) -> Self {
        let needed = |door: &&Door| {
            let mut programs = door.keys.iter().filter(|closed| closed.kind == Kind::Programs);
            Some(door.lock) == lock || programs.any(|closed| !known(&closed.id))
        };
        Self {
            open: if lock.is_some() { Vec::new() } else { self.open.clone() },
            doors: self.doors.iter().filter(needed).cloned().collect(),
        }
    }

    fn is_same(&self, other: &Self) -> bool {
        self.doors == other.doors && self.open.iter().map(|main| main.id).eq(other.open.iter().map(|main| main.id))
    }
}

/// All keys of the saved memory. The kernel holds one, and it has no `Debug`.
pub struct Keys {
    /// The key from the firmware of a computer without a password.
    board: Option<MainKey>,
    /// The disk can have a system under a key that [`Outside::retire`] took away.
    old_system: bool,
    /// What the disk has. `None`: the disk gave no answer, so CranOS writes nothing over it.
    table: Option<Table>,
    /// This file is good. The other one gets new contents before it.
    good: Name,
    protection: Protection,
    ring: Vec<Main>,
    is_open: bool,
    present: Option<Attempt>,
    next: Option<Attempt>,
    coming: Option<Coming>,
    problem: Option<&'static str>,
    attempts: u64,
}

impl Keys {
    /// A computer without a password and without a boot disk.
    pub const fn new() -> Self {
        Self {
            board: None,
            old_system: false,
            table: Some(Table { open: Vec::new(), doors: Vec::new() }),
            good: Name::StoreKey,
            protection: Protection::Open,
            ring: Vec::new(),
            is_open: true,
            present: None,
            next: None,
            coming: None,
            problem: None,
            attempts: 0,
        }
    }

    /// The state after the start of the computer. `store` and `copy` are `STORE.KEY` and `STORE.BAK`, `board` is
    /// the key from the firmware.
    pub fn at_start(store: File, copy: File, protection: &Protection, board: Option<MainKey>) -> Self {
        let table = |file: &File| match file {
            File::Content(bytes) => Table::decode(bytes),
            _ => None,
        };
        let unreadable = [&store, &copy].iter().any(|file| matches!(file, File::Unreadable));
        let (table, good) = match (table(&store), table(&copy)) {
            (Some(table), _) => (Some(table), Name::StoreKey),
            (None, Some(table)) => (Some(table), Name::StoreCopy),
            _ => ((!unreadable).then(Table::default), Name::StoreKey),
        };
        let is_open = *protection == Protection::Open;
        let problem = table.is_none().then_some(UNREADABLE);
        // A computer with a password needs no key without one.
        let board = board.filter(|_| is_open);
        let mut keys = Self { board, table, good, protection: protection.clone(), is_open, problem, ..Self::new() };
        if is_open {
            keys.ring = keys.open_keys();
        }
        keys
    }

    /// The key from the firmware, before CranOS knows if the computer has a password.
    pub fn set_board(&mut self, key: Option<MainKey>) {
        self.board = key;
    }

    pub fn take_board(&mut self) -> Option<MainKey> {
        self.board.take()
    }

    pub fn has_board(&self) -> bool {
        self.board.is_some()
    }

    /// Another kernel takes over without a start of the firmware. All keys leave the memory of this one. Only the
    /// key of the firmware goes to the next kernel. A computer with a password has none. The next kernel reads
    /// `STORE.KEY` itself, so a person with a password types it again.
    pub fn leave(&mut self) -> Option<MainKey> {
        // A computer with a password still writes no open copy.
        let nothing = Self { is_open: false, protection: self.protection.clone(), ..Self::new() };
        core::mem::replace(self, nothing).board.take()
    }

    /// Reads the files again after [`Found::Unreadable`]. With a password the keys then wait for it.
    pub fn read_again(&mut self, store: File, copy: File) {
        let new = Self::at_start(store, copy, &self.protection, None);
        if self.table.is_none() && new.table.is_some() {
            let (board, old_system, attempts) = (self.board.take(), self.old_system, self.attempts);
            *self = Self { board, old_system, attempts, ..new };
        }
    }

    /// The disk can have a system under a key that is gone. A person with a copy of the firmware could still open
    /// it, so CranOS overwrites it.
    pub fn has_old_system(&self) -> bool {
        self.old_system
    }

    /// The disk has no such system any more.
    pub fn old_system_left(&mut self) {
        self.old_system = false;
    }

    /// The keys that need no password.
    fn open_keys(&self) -> Vec<Main> {
        let open = self.table.iter().flat_map(|table| &table.open);
        open.map(|key| Main { kind: Kind::Programs, lay_open: true, key: key.clone() }).collect()
    }

    fn lock(&self) -> Option<Id> {
        match &self.protection {
            Protection::Password(key) => Some(key.id()),
            _ => None,
        }
    }

    pub fn state(&self) -> State {
        match &self.present {
            _ if self.is_open => State::Ready,
            Some(attempt) if attempt.right => State::Opening,
            _ => State::Locked,
        }
    }

    fn knows(&self, id: &Id) -> bool {
        self.ring.iter().any(|main| main.key.id == *id)
    }

    /// Finds the main key with this number.
    pub fn find(&self, id: &Id) -> Found<&MainKey> {
        let mut all = self.ring.iter().map(|main| &*main.key).chain(&self.board);
        match all.find(|key| key.id == *id) {
            Some(key) => Found::Key(key),
            None if self.state() != State::Ready => Found::Later,
            None if self.table.is_none() => Found::Unreadable,
            None => Found::Nothing,
        }
    }

    /// Opens the head of the copy `name`.
    pub fn open(&self, name: &str, head: &[u8]) -> Result<Sealed, Closed> {
        let id = sealed::key_id(head).ok_or(Closed::Damaged)?;
        match self.find(&id) {
            // The number of the key is right, so each fault is in the copy.
            Found::Key(main) => Sealed::open(name, main, head).map_err(|_| Closed::Damaged),
            Found::Later => Err(Closed::Later),
            Found::Unreadable => Err(Closed::Unreadable),
            Found::Nothing => Err(Closed::NoKey),
        }
    }

    /// A processor or the disk works on the keys. This ends soon.
    pub fn comes_soon(&self) -> bool {
        self.state() == State::Opening || self.coming.is_some()
    }

    /// The key for new copies. `None`: the memory of the programs lies open on a computer without a password.
    pub fn for_save(&self, kind: Kind) -> Result<Option<&MainKey>, &'static str> {
        match (&self.protection, kind) {
            (Protection::Open, Kind::Programs) => Ok(None),
            (Protection::Open, Kind::Systems) => self.board.as_ref().map(Some).ok_or(NO_BOARD_KEY),
            _ => {
                let newest = self.ring.iter().rev().find(|main| main.kind == kind && !main.lay_open);
                newest.map(|main| Some(&*main.key)).ok_or(self.problem.unwrap_or(LOCKED))
            }
        }
    }

    fn begin(&mut self, door: Door, typed: &Typed) -> (Attempt, Derive) {
        self.attempts += 1;
        let work = typed.derive(&door.salt, door.rounds);
        (Attempt { number: self.attempts, door, right: false, key: None }, work)
    }

    /// A person typed the present password `key`. Returns the PBKDF2 that opens the keys, and its number.
    /// `salt` is for a computer without keys for this password.
    pub fn typed(&mut self, typed: &Typed, key: &lock::Key, salt: [u8; 16]) -> Option<(u64, Derive)> {
        self.present = None;
        let table = self.table.as_ref().filter(|_| !self.is_open)?;
        let lock = key.id();
        let door = table.doors.iter().find(|door| door.lock == lock).cloned();
        let (attempt, work) = self.begin(door.unwrap_or(Door::new(lock, salt, key.rounds())), typed);
        let number = attempt.number;
        self.present = Some(attempt);
        Some((number, work))
    }

    /// The lock knows if the password was right.
    pub fn checked(&mut self, right: bool) {
        match &mut self.present {
            Some(attempt) if right => attempt.right = true,
            // Without a readable file the keys stay away in this run of CranOS.
            None => self.is_open |= right,
            _ => self.present = None,
        }
    }

    /// A person typed the new password. The number of its `LOCK.KEY` comes with [`Self::write`].
    pub fn typed_new(&mut self, typed: &Typed, salt: [u8; 16], rounds: u32) -> (u64, Derive) {
        let (attempt, work) = self.begin(Door::new([0; 16], salt, rounds), typed);
        let number = attempt.number;
        self.next = Some(attempt);
        (number, work)
    }

    /// The person changes no password now.
    pub fn drop_new(&mut self) {
        self.next = None;
    }

    /// Somebody still needs the result of this PBKDF2.
    pub fn wants(&self, number: u64) -> bool {
        [&self.present, &self.next].into_iter().flatten().any(|attempt| attempt.number == number)
    }

    /// The result of a PBKDF2.
    pub fn derived(&mut self, number: u64, key: Key) {
        let mut all = [&mut self.present, &mut self.next].into_iter().flatten();
        if let Some(attempt) = all.find(|attempt| attempt.number == number) {
            attempt.key = Some(key);
        }
    }

    /// A PBKDF2 has no result yet.
    pub fn is_deriving(&self) -> bool {
        [&self.present, &self.next].into_iter().flatten().any(|attempt| attempt.key.is_none())
    }

    /// [`Self::write`] can write the keys now.
    pub fn is_ready(&self) -> bool {
        self.present.is_none() && self.coming.is_none() && !self.is_deriving()
    }

    /// The keys that are missing for new copies.
    fn fresh(&mut self, random: Random) -> Vec<Main> {
        let mut fresh = Vec::new();
        for kind in Kind::ALL {
            if self.ring.iter().all(|main| main.kind != kind || main.lay_open) {
                match MainKey::random(random) {
                    Ok(key) => fresh.push(Main { kind, lay_open: false, key: Arc::new(key) }),
                    // The next unlock tries it again.
                    Err(why) => self.problem = Some(why),
                }
            }
        }
        fresh
    }

    fn other(&self) -> Name {
        if self.good == Name::StoreKey { Name::StoreCopy } else { Name::StoreKey }
    }

    /// Opens the keys after the right password. Returns the files that CranOS now writes in this order. After
    /// that it calls [`Self::written`].
    pub fn step(&mut self, random: Random) -> Option<Vec<Write>> {
        let Attempt { mut door, key, .. } = self.present.take_if(|attempt| attempt.right && attempt.key.is_some())?;
        let password = key?;
        let table = self.table.clone()?;
        self.is_open = true;
        self.problem = None;
        self.ring = self.open_keys();
        for closed in &door.keys {
            let Some(key) = closed.open(&password) else {
                // A file with one wrong key gives none of its keys.
                self.ring = self.open_keys();
                self.problem = Some(UNFIT);
                return None;
            };
            if !table.lies_open(&closed.id) {
                self.ring.push(Main { kind: closed.kind, lay_open: closed.lay_open, key: Arc::new(key) });
            }
        }
        let fresh = self.fresh(random);
        let all: Vec<_> = self.ring.iter().chain(&fresh).collect();
        if !all.iter().map(|main| (main.key.id, main.lay_open)).eq(door.keys.iter().map(|one| (one.id, one.lay_open))) {
            door.fill(&password, &all);
        }
        let lock = door.lock;
        let mut wide = table.clone();
        wide.put(door);
        let new = wide.tidy(Some(lock), |id| self.knows(id));
        if new.is_same(&table) {
            return None;
        }
        let mut writes = Vec::new();
        if !wide.is_same(&new) {
            // An older password in the copy of the lock would need a door that goes away now.
            writes.push((Name::LockCopy, lock_file(&self.protection)));
        }
        let first = writes.len() + 1;
        writes.extend([self.other(), self.good].map(|name| (name, new.encode())));
        self.coming = Some(Coming { table: new, fresh, writes: writes.len(), first });
        Some(writes)
    }

    /// `count`: so many files from [`Self::step`] are on the disk. The other ones failed.
    pub fn written(&mut self, count: usize) {
        let Some(Coming { table, fresh, writes, first }) = self.coming.take() else { return };
        if count == writes {
            self.table = Some(table);
            self.ring.extend(fresh);
        } else {
            // A key that lies on no disk closes no copy. The next unlock tries it again.
            self.problem = Some(NOT_WRITTEN);
            if count >= first {
                self.good = self.other();
            }
        }
    }

    fn write_table(&mut self, table: Table, out: &mut impl Outside) -> Result<(), String> {
        let file = table.encode();
        let (first, second) = (self.other(), self.good);
        out.write(first, &file)?;
        self.good = first;
        out.write(second, &file)?;
        self.good = second;
        self.table = Some(table);
        Ok(())
    }

    /// Sets, changes or removes the password. `key`: the new `LOCK.KEY`, or `None` for a computer without a
    /// password. After an error the old password is still good.
    pub fn write(&mut self, key: Option<&lock::Key>, random: Random, out: &mut impl Outside) -> Result<(), String> {
        let mut wide = self.table.clone().ok_or(UNREADABLE)?;
        if !self.is_ready() {
            return Err(BUSY.into());
        }
        let mut fresh = Vec::new();
        match key {
            Some(key) => {
                let next = self.next.take().ok_or(BUSY)?;
                let password = next.key.ok_or(BUSY)?;
                fresh = self.fresh(random);
                let mut door = Door { lock: key.id(), ..next.door };
                door.fill(&password, &self.ring.iter().chain(&fresh).collect::<Vec<_>>());
                wide.put(door);
            }
            None => {
                let programs = self.ring.iter().filter(|main| main.kind == Kind::Programs);
                let missing: Vec<_> =
                    programs.filter(|main| !wide.lies_open(&main.key.id)).map(|main| main.key.clone()).collect();
                wide.open.extend(missing);
            }
        }
        self.write_table(wide, out)?;
        if let Some(board) = &self.board {
            // After a power cut here the computer has neither a password nor this key.
            out.retire(&board.id)?;
            self.board = None;
            self.old_system = true;
        }
        // The copy of the lock holds the old state while the lock changes.
        out.write(Name::LockCopy, &lock_file(&self.protection))?;
        let new = key.map_or(Protection::Open, |key| Protection::Password(key.clone()));
        out.write(Name::LockKey, &lock_file(&new))?;
        self.protection = new;
        self.is_open = true;
        match key {
            Some(_) => self.ring.extend(fresh),
            None => {
                self.ring = self.open_keys();
                // The next start of the computer makes a key for the systems.
                self.problem = None;
            }
        }
        // The change is on the disk. After an error here the next unlock does the rest.
        if out.write(Name::LockCopy, &lock_file(&self.protection)).is_ok()
            && let Some(table) = &self.table
        {
            let new = table.tidy(self.lock(), |id| self.knows(id));
            if !new.is_same(table) {
                let _ = self.write_table(new, out);
            }
        }
        Ok(())
    }
}

impl Default for Keys {
    fn default() -> Self {
        Self::new()
    }
}

fn lock_file(protection: &Protection) -> Vec<u8> {
    lock::encode(match protection {
        Protection::Password(key) => Some(key),
        _ => None,
    })
}
