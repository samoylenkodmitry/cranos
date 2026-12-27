#![forbid(unsafe_code)]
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
//! A door that the present password does not open can hold the keys of kept programs. It stays until the person
//! types its password or deletes these programs. The person can have removed `LOCK.KEY` with another system. The
//! keys behind such a door move to the door of the present password. They close no new copy either.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use sha2::{Digest, Sha256};

use crate::lock::{self, Derive, File, Protection, Typed};
use crate::sealed::{self, Key, MainKey, Random, Sealed};
use crate::win_snapshot::BinReader;

pub type Id = [u8; 16];

const MAGIC: &[u8; 8] = b"CRANKEY1";
const SUM: usize = 32;
/// A longer file is not from CranOS.
pub const MAX_FILE: usize = 64 * 1024;
// The start of the text that belongs to a closed main key.
const LABEL: &[u8] = b"CranOS main key behind a password";
const LABEL_TEXT_LEN: usize = LABEL.len() + 1 + 16;
const UNREADABLE: &str = "CranOS cannot read the file EFI/cranos/STORE.KEY";
const UNFIT: &str = "the file EFI/cranos/STORE.KEY does not fit the password";
const NOT_WRITTEN: &str = "the boot disk took no key for the saved memory";
const BUSY: &str = "the keys are on their way to the disk";
const LOCKED: &str = "this computer is locked";
const NO_BOARD_KEY: &str = "the firmware keeps no key";

/// The answer to a password from before.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Older {
    /// Its keys are here and on the disk.
    Opened,
    Wrong,
    /// The boot disk took no file.
    NotWritten,
    /// The keys behind the present password are not here.
    Locked,
}

/// The copies that a main key closes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    Programs,
    Systems,
}

impl Kind {
    const ALL: [Self; 2] = [Self::Programs, Self::Systems];

    // The number in the file. `retired`: this key closes no new copy. It was on the disk without a password one
    // time, or behind a password from before.
    fn code(self, retired: bool) -> u8 {
        self as u8 | u8::from(retired) << 1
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

// A main key that a password closes.
#[derive(Clone, PartialEq, Eq)]
struct ClosedKey {
    kind: Kind,
    retired: bool,
    id: Id,
    closed: [u8; 48],
}

// One password that opens main keys.
#[derive(Clone, PartialEq, Eq)]
struct Door {
    // The number of the `LOCK.KEY` with this password, see [`lock::Key::id`].
    lock: Id,
    salt: [u8; 16],
    rounds: u32,
    keys: Vec<ClosedKey>,
}

// The contents of the file.
#[derive(Clone, Default)]
struct Table {
    // The keys of the programs that need no password.
    open: Vec<Arc<MainKey>>,
    doors: Vec<Door>,
}

// An opened main key.
struct Main {
    kind: Kind,
    retired: bool,
    key: Arc<MainKey>,
}

// The second PBKDF2 for a password that a person typed.
struct Attempt {
    number: u64,
    door: Door,
    // The lock took the password.
    right: bool,
    key: Option<Key>,
}

// New contents on their way to the disk.
struct Coming {
    table: Table,
    fresh: Vec<Main>,
    // The answer to [`Keys::typed_old`] after the writes.
    is_old: bool,
    writes: usize,
    // The number of writes until the first file has the new contents.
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

// What lies readable beside a closed key. Without the password nobody can change it. A person can know a retired
// key, so this person must not make CranOS use it for new copies.
struct Label {
    text: [u8; LABEL_TEXT_LEN],
    // The same text always closes the same key, because one number belongs to one key. Another text has another
    // nonce. Each door has a salt of its own.
    nonce: [u8; 12],
}

impl Label {
    fn new(kind: Kind, retired: bool, id: &Id) -> Self {
        let mut text = [0u8; LABEL_TEXT_LEN];
        text[..LABEL.len()].copy_from_slice(LABEL);
        text[LABEL.len()] = kind.code(retired);
        text[LABEL.len() + 1..].copy_from_slice(id);
        let hash = Sha256::digest(text);
        Self {
            nonce: core::array::from_fn(|at| hash[at]),
            text,
        }
    }
}

impl ClosedKey {
    fn new(main: &Main, door: &Key) -> Self {
        let Main { kind, retired, key } = main;
        let label = Label::new(*kind, *retired, &key.id);
        let closed = door.wrap(&key.key, &label.nonce, &[&label.text]);
        Self {
            kind: *kind,
            retired: *retired,
            id: key.id,
            closed,
        }
    }

    fn open(&self, door: &Key) -> Option<MainKey> {
        let label = Label::new(self.kind, self.retired, &self.id);
        let key = door.unwrap(&self.closed, &label.nonce, &[&label.text])?;
        Some(MainKey { id: self.id, key })
    }
}

impl Door {
    fn new(lock: Id, salt: [u8; 16], rounds: u32) -> Self {
        Self {
            lock,
            salt,
            rounds,
            keys: Vec::new(),
        }
    }

    fn programs(&self) -> impl Iterator<Item = &ClosedKey> {
        self.keys
            .iter()
            .filter(|closed| closed.kind == Kind::Programs)
    }

    fn fill_iter<'a>(&mut self, key: &Key, all: impl IntoIterator<Item = &'a Main>) {
        self.keys.clear();
        self.keys
            .extend(all.into_iter().map(|main| ClosedKey::new(main, key)));
    }
}

impl Table {
    fn encoded_len(&self) -> usize {
        let keys_len: usize = self
            .doors
            .iter()
            .map(|door| 16 + 16 + 4 + 2 + door.keys.len() * 65)
            .sum();
        MAGIC.len() + 2 + self.open.len() * 48 + 2 + keys_len + SUM
    }

    fn encode_into(&self, out: &mut Vec<u8>) {
        let exact_len = self.encoded_len();
        out.clear();
        out.reserve(exact_len);
        out.extend_from_slice(MAGIC);
        out.extend_from_slice(&(self.open.len() as u16).to_le_bytes());
        for main in &self.open {
            out.extend_from_slice(&main.id);
            out.extend_from_slice(main.key.bytes());
        }
        out.extend_from_slice(&(self.doors.len() as u16).to_le_bytes());
        for door in &self.doors {
            out.extend_from_slice(&door.lock);
            out.extend_from_slice(&door.salt);
            out.extend_from_slice(&door.rounds.to_le_bytes());
            out.extend_from_slice(&(door.keys.len() as u16).to_le_bytes());
            for closed in &door.keys {
                out.push(closed.kind.code(closed.retired));
                out.extend_from_slice(&closed.id);
                out.extend_from_slice(&closed.closed);
            }
        }
        let sum = Sha256::digest(&out[..]);
        out.extend_from_slice(&sum);
    }

    fn encode(&self) -> Vec<u8> {
        let mut out = Vec::with_capacity(self.encoded_len());
        self.encode_into(&mut out);
        out
    }

    fn decode(file: &[u8]) -> Option<Self> {
        let (body, sum) = file.split_at_checked(file.len().checked_sub(SUM)?)?;
        if file.len() > MAX_FILE || !body.starts_with(MAGIC) || Sha256::digest(body)[..] != *sum {
            return None;
        }
        Self::read(&body[MAGIC.len()..]).ok()
    }

    fn read(body: &[u8]) -> Result<Self, &'static str> {
        let mut reader = BinReader::new(body);
        let open_count = usize::from(reader.take_u16()?);
        let mut table = Self::default();
        table
            .open
            .reserve_exact(open_count.min(reader.remaining() / 48));
        for _ in 0..open_count {
            let id = reader.take_array()?;
            table.open.push(Arc::new(MainKey {
                id,
                key: Key::take(&mut reader.take_array()?),
            }));
        }
        let door_count = usize::from(reader.take_u16()?);
        table
            .doors
            .reserve_exact(door_count.min(reader.remaining() / 38));
        for _ in 0..door_count {
            let mut door = Door::new(
                reader.take_array()?,
                reader.take_array()?,
                reader.take_u32()?,
            );
            if !lock::ROUNDS.contains(&door.rounds) {
                return Err("a cost of hours");
            }
            let key_count = usize::from(reader.take_u16()?);
            door.keys
                .reserve_exact(key_count.min(reader.remaining() / 65));
            for _ in 0..key_count {
                let (kind, retired) = Kind::from_code(reader.take_u8()?).ok_or("an unknown key")?;
                door.keys.push(ClosedKey {
                    kind,
                    retired,
                    id: reader.take_array()?,
                    closed: reader.take_array()?,
                });
            }
            table.doors.push(door);
        }
        reader.finish()?;
        Ok(table)
    }

    // Adds a door or takes the place of the door with the same lock.
    fn put(&mut self, door: Door) {
        match self.doors.iter_mut().find(|other| other.lock == door.lock) {
            Some(other) => *other = door,
            None => self.doors.push(door),
        }
    }

    fn lies_open(&self, id: &Id) -> bool {
        self.open.iter().any(|main| main.id == *id)
    }

    fn needs_tidy(&self, lock: Option<Id>, known: impl Fn(&Id) -> bool) -> bool {
        if lock.is_some() && !self.open.is_empty() {
            return true;
        }
        self.doors.iter().any(|door| {
            Some(door.lock) != lock && !door.programs().any(|closed| !known(&closed.id))
        })
    }

    // Leaves out what the present state does not need: other doors to keys that are `known`, and keys without a
    // password on a computer with one. `lock`: the present password. The keys behind another password stay.
    fn tidy(&self, lock: Option<Id>, known: impl Fn(&Id) -> bool) -> Self {
        self.tidy_with_put(None, lock, known)
    }

    fn tidy_with_put(
        &self,
        mut put_door: Option<Door>,
        lock: Option<Id>,
        known: impl Fn(&Id) -> bool,
    ) -> Self {
        let open = if lock.is_some() {
            Vec::new()
        } else {
            self.open.clone()
        };
        let put_lock = put_door.as_ref().map(|d| d.lock);
        let mut doors = Vec::with_capacity(self.doors.len() + usize::from(put_door.is_some()));
        let mut inserted = false;
        for door in &self.doors {
            if put_lock == Some(door.lock) {
                if let Some(d) = put_door.take()
                    && (Some(d.lock) == lock || d.programs().any(|closed| !known(&closed.id)))
                {
                    doors.push(d);
                }
                inserted = true;
            } else if Some(door.lock) == lock || door.programs().any(|closed| !known(&closed.id)) {
                doors.push(door.clone());
            }
        }
        if !inserted
            && let Some(d) = put_door
            && (Some(d.lock) == lock || d.programs().any(|closed| !known(&closed.id)))
        {
            doors.push(d);
        }
        Self { open, doors }
    }

    fn is_same(&self, other: &Self) -> bool {
        self.doors == other.doors
            && self
                .open
                .iter()
                .map(|main| main.id)
                .eq(other.open.iter().map(|main| main.id))
    }
}

/// All keys of the saved memory. The kernel holds one, and it has no `Debug`.
pub struct Keys {
    // The key from the firmware of a computer without a password.
    board: Option<MainKey>,
    // The disk can have a system under a key that [`Outside::retire`] took away.
    old_system: bool,
    // What the disk has. `None`: the disk gave no answer, so CranOS writes nothing over it.
    table: Option<Table>,
    // This file is good. The other one gets new contents before it.
    good: Name,
    protection: Protection,
    lock_id: Option<Id>,
    ring: Vec<Main>,
    is_open: bool,
    present: Option<Attempt>,
    next: Option<Attempt>,
    // The password from before, for each door that has no other password.
    old: Vec<Attempt>,
    old_end: Option<Older>,
    // Opens the door of the present password. So a key from behind another door can move there.
    password: Option<Key>,
    coming: Option<Coming>,
    problem: Option<&'static str>,
    // A first password failed after its door reached the disk. No copy has these keys.
    unused: Vec<Id>,
    attempts: u64,
}

impl Keys {
    /// A computer without a password and without a boot disk.
    pub const fn new() -> Self {
        Self {
            board: None,
            old_system: false,
            table: Some(Table {
                open: Vec::new(),
                doors: Vec::new(),
            }),
            good: Name::StoreKey,
            protection: Protection::Open,
            lock_id: None,
            ring: Vec::new(),
            is_open: true,
            present: None,
            next: None,
            old: Vec::new(),
            old_end: None,
            password: None,
            coming: None,
            problem: None,
            unused: Vec::new(),
            attempts: 0,
        }
    }

    /// The state after the start of the computer. `store` and `copy` are `STORE.KEY` and `STORE.BAK`, `board` is
    /// the key from the firmware.
    pub fn at_start(
        store: File,
        copy: File,
        protection: &Protection,
        board: Option<MainKey>,
    ) -> Self {
        let table = |file: &File| match file {
            File::Content(bytes) => Table::decode(bytes),
            _ => None,
        };
        let unreadable = [&store, &copy]
            .iter()
            .any(|file| matches!(file, File::Unreadable));
        let (table, good) = match (table(&store), table(&copy)) {
            (Some(table), _) => (Some(table), Name::StoreKey),
            (None, Some(table)) => (Some(table), Name::StoreCopy),
            _ => ((!unreadable).then(Table::default), Name::StoreKey),
        };
        let is_open = *protection == Protection::Open;
        let lock_id = protection_lock_id(protection);
        let problem = table.is_none().then_some(UNREADABLE);
        // A computer with a password needs no key without one.
        let board = board.filter(|_| is_open);
        let mut keys = Self {
            board,
            table,
            good,
            protection: protection.clone(),
            lock_id,
            is_open,
            problem,
            ..Self::new()
        };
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
        let nothing = Self {
            is_open: false,
            protection: self.protection.clone(),
            lock_id: self.lock_id,
            ..Self::new()
        };
        core::mem::replace(self, nothing).board.take()
    }

    /// Reads the files again after [`Found::Unreadable`]. With a password the keys then wait for it.
    pub fn read_again(&mut self, store: File, copy: File) {
        let new = Self::at_start(store, copy, &self.protection, None);
        if self.table.is_none() && new.table.is_some() {
            let (board, old_system, attempts) = (self.board.take(), self.old_system, self.attempts);
            *self = Self {
                board,
                old_system,
                attempts,
                ..new
            };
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

    // The keys that need no password.
    fn fill_open_keys(table: Option<&Table>, out: &mut Vec<Main>) {
        out.clear();
        if let Some(table) = table {
            out.reserve(table.open.len());
            out.extend(table.open.iter().map(|key| Main {
                kind: Kind::Programs,
                retired: true,
                key: key.clone(),
            }));
        }
    }

    fn open_keys(&self) -> Vec<Main> {
        let mut out = Vec::new();
        Self::fill_open_keys(self.table.as_ref(), &mut out);
        out
    }

    fn lock(&self) -> Option<Id> {
        self.lock_id
    }

    /// Encodes the current in-memory key table into caller-owned `out` without allocating a new
    /// `Vec`, returning `false` when no table is loaded.
    pub fn encode_table_into(&self, out: &mut Vec<u8>) -> bool {
        let Some(table) = &self.table else {
            out.clear();
            return false;
        };
        table.encode_into(out);
        true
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
                let newest = self
                    .ring
                    .iter()
                    .rev()
                    .find(|main| main.kind == kind && !main.retired);
                newest
                    .map(|main| Some(&*main.key))
                    .ok_or(self.problem.unwrap_or(LOCKED))
            }
        }
    }

    fn begin(&mut self, door: Door, typed: &Typed) -> (Attempt, Derive) {
        self.attempts += 1;
        let work = typed.derive(&door.salt, door.rounds);
        (
            Attempt {
                number: self.attempts,
                door,
                right: false,
                key: None,
            },
            work,
        )
    }

    /// A person typed the present password `key`. Returns the PBKDF2 that opens the keys, and its number.
    /// `salt` is for a computer without keys for this password.
    pub fn typed(
        &mut self,
        typed: &Typed,
        key: &lock::Key,
        salt: [u8; 16],
    ) -> Option<(u64, Derive)> {
        self.present = None;
        let table = self.table.as_ref().filter(|_| !self.is_open)?;
        let lock = key.id();
        let door = table.doors.iter().find(|door| door.lock == lock).cloned();
        let (attempt, work) =
            self.begin(door.unwrap_or(Door::new(lock, salt, key.rounds())), typed);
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

    // The doors to programs with another password than the present one.
    fn old_doors(&self) -> impl Iterator<Item = &Door> {
        let lock = self.lock();
        let doors = self
            .table
            .iter()
            .flat_map(|table| &table.doors)
            .filter(move |door| Some(door.lock) != lock);
        doors.filter(|door| door.programs().any(|closed| !self.knows(&closed.id)))
    }

    /// A password from before opens the key with this number.
    pub fn is_behind_old(&self, id: &Id) -> bool {
        !self.knows(id)
            && self
                .old_doors()
                .any(|door| door.programs().any(|closed| closed.id == *id))
    }

    /// Reusable-buffer variant of [`Self::typed_old`], clearing `works_out` first.
    pub fn typed_old_into(&mut self, typed: &Typed, works_out: &mut Vec<(u64, Derive)>) {
        works_out.clear();
        self.drop_old();
        let has_doors = self.old_doors().next().is_some();
        let is_ready = self.state() == State::Ready && self.is_ready();
        self.old_end = match self.protection {
            _ if !has_doors => Some(Older::Wrong),
            Protection::Open if is_ready => None,
            _ if is_ready && self.password.is_some() => None,
            _ => Some(Older::Locked),
        };
        if self.old_end.is_some() {
            return;
        }
        let lock = self.lock_id;
        let ring = &self.ring;
        let Some(table) = self.table.as_ref() else {
            return;
        };
        for door in &table.doors {
            if Some(door.lock) == lock
                || !door
                    .programs()
                    .any(|closed| !ring.iter().any(|main| main.key.id == closed.id))
            {
                continue;
            }
            self.attempts += 1;
            let number = self.attempts;
            let work = typed.derive(&door.salt, door.rounds);
            self.old.push(Attempt {
                number,
                door: door.clone(),
                right: false,
                key: None,
            });
            works_out.push((number, work));
        }
    }

    /// A person typed a password from before. Returns one PBKDF2 for each door that it can open.
    pub fn typed_old(&mut self, typed: &Typed) -> Vec<(u64, Derive)> {
        let mut works = Vec::new();
        self.typed_old_into(typed, &mut works);
        works
    }

    /// The person ended the question for the password from before.
    pub fn drop_old(&mut self) {
        self.old.clear();
        self.old_end = None;
    }

    /// The answer to [`Self::typed_old`]. It comes one time.
    pub fn old_end(&mut self) -> Option<Older> {
        self.old_end.take()
    }

    fn attempts(&self) -> impl Iterator<Item = &Attempt> {
        self.present.iter().chain(&self.next).chain(&self.old)
    }

    /// Somebody still needs the result of this PBKDF2.
    pub fn wants(&self, number: u64) -> bool {
        self.attempts().any(|attempt| attempt.number == number)
    }

    /// The result of a PBKDF2.
    pub fn derived(&mut self, number: u64, key: Key) {
        let mut all = self
            .present
            .iter_mut()
            .chain(&mut self.next)
            .chain(&mut self.old);
        if let Some(attempt) = all.find(|attempt| attempt.number == number) {
            attempt.key = Some(key);
        }
    }

    /// A PBKDF2 has no result yet.
    pub fn is_deriving(&self) -> bool {
        self.attempts().any(|attempt| attempt.key.is_none())
    }

    /// [`Self::write`] can write the keys now.
    pub fn is_ready(&self) -> bool {
        self.present.is_none()
            && self.old.is_empty()
            && self.coming.is_none()
            && !self.is_deriving()
    }

    // The keys that are missing for new copies.
    fn fresh(&mut self, random: Random) -> Vec<Main> {
        let mut fresh = Vec::new();
        for kind in Kind::ALL {
            if self
                .ring
                .iter()
                .all(|main| main.kind != kind || main.retired)
            {
                match MainKey::random(random) {
                    Ok(key) => fresh.push(Main {
                        kind,
                        retired: false,
                        key: Arc::new(key),
                    }),
                    // The next unlock tries it again.
                    Err(why) => self.problem = Some(why),
                }
            }
        }
        fresh
    }

    fn other(&self) -> Name {
        if self.good == Name::StoreKey {
            Name::StoreCopy
        } else {
            Name::StoreKey
        }
    }

    /// Opens the keys after the right password. Returns the files that CranOS now writes in this order. After
    /// that it calls [`Self::written`].
    pub fn step(&mut self, random: Random) -> Option<Vec<Write>> {
        if self.coming.is_some() {
            return None;
        }
        self.open_present(random).or_else(|| self.open_old())
    }

    // Begins to write `table`. `is_wide`: the disk has a door that goes away now.
    fn bring(&mut self, table: Table, fresh: Vec<Main>, is_wide: bool, is_old: bool) -> Vec<Write> {
        let mut writes = Vec::with_capacity(if is_wide { 3 } else { 2 });
        if is_wide {
            // An older password in the copy of the lock would need this door.
            writes.push((Name::LockCopy, lock_file(&self.protection)));
        }
        let first = writes.len() + 1;
        let encoded = table.encode();
        writes.push((self.other(), encoded.clone()));
        writes.push((self.good, encoded));
        self.coming = Some(Coming {
            table,
            fresh,
            is_old,
            writes: writes.len(),
            first,
        });
        writes
    }

    // Opens the keys behind a password from before.
    fn open_old(&mut self) -> Option<Vec<Write>> {
        if self.old.is_empty() || self.is_deriving() {
            return None;
        }
        let mut found: Vec<Main> = Vec::new();
        for Attempt { door, key, .. } in core::mem::take(&mut self.old) {
            let password = key?;
            const STACK_DOOR_KEYS: usize = 16;
            if door.keys.len() <= STACK_DOOR_KEYS {
                let mut opened: [Option<MainKey>; STACK_DOOR_KEYS] =
                    [const { None }; STACK_DOOR_KEYS];
                let mut all_ok = true;
                for (i, closed) in door.keys.iter().enumerate() {
                    match closed.open(&password) {
                        Some(k) => opened[i] = Some(k),
                        None => {
                            all_ok = false;
                            break;
                        }
                    }
                }
                if all_ok {
                    for (slot, closed) in opened.iter_mut().zip(&door.keys) {
                        if closed.kind == Kind::Programs
                            && let Some(key) = slot.take()
                            && !self.knows(&key.id)
                            && found.iter().all(|main| main.key.id != key.id)
                        {
                            found.push(Main {
                                kind: Kind::Programs,
                                retired: true,
                                key: Arc::new(key),
                            });
                        }
                    }
                }
            } else {
                let mut opened = Vec::with_capacity(door.keys.len());
                let mut all_ok = true;
                for closed in &door.keys {
                    match closed.open(&password) {
                        Some(k) => opened.push(k),
                        None => {
                            all_ok = false;
                            break;
                        }
                    }
                }
                // CranOS prepares the systems again.
                if all_ok {
                    for (key, closed) in opened.into_iter().zip(&door.keys) {
                        if closed.kind == Kind::Programs
                            && !self.knows(&key.id)
                            && found.iter().all(|main| main.key.id != key.id)
                        {
                            found.push(Main {
                                kind: Kind::Programs,
                                retired: true,
                                key: Arc::new(key),
                            });
                        }
                    }
                }
            }
        }
        if found.is_empty() {
            self.old_end = Some(Older::Wrong);
            return None;
        }
        let known = |id: &Id| self.knows(id) || found.iter().any(|main| main.key.id == *id);
        let cur_table = self.table.as_ref()?;
        let table = match self.lock() {
            Some(lock) => {
                let present = cur_table
                    .doors
                    .iter()
                    .find(|door| door.lock == lock)
                    .cloned();
                let (Some(mut door), Some(password)) = (present, &self.password) else {
                    self.old_end = Some(Older::Locked);
                    return None;
                };
                door.fill_iter(password, self.ring.iter().chain(&found));
                cur_table.tidy_with_put(Some(door), Some(lock), known)
            }
            // The memory of the programs lies open on a computer without a password.
            None => {
                let mut tidy = cur_table.tidy(None, known);
                tidy.open.reserve(found.len());
                tidy.open.extend(found.iter().map(|main| main.key.clone()));
                tidy
            }
        };
        Some(self.bring(table, found, true, true))
    }

    /// The person deleted some copies. A password from before stays while a copy still needs one of its keys. Returns
    /// the files like [`Self::step`].
    pub fn forget_old(&mut self, is_needed: impl Fn(&Id) -> bool) -> Option<Vec<Write>> {
        if !self.is_ready() {
            return None;
        }
        let old = self.table.as_ref()?;
        let lock = self.lock();
        if !old.needs_tidy(lock, |id| self.knows(id) || !is_needed(id)) {
            return None;
        }
        let table = old.tidy(lock, |id| self.knows(id) || !is_needed(id));
        if table.is_same(old) {
            return None;
        }
        Some(self.bring(table, Vec::new(), true, false))
    }

    fn open_present(&mut self, random: Random) -> Option<Vec<Write>> {
        let Attempt { mut door, key, .. } = self
            .present
            .take_if(|attempt| attempt.right && attempt.key.is_some())?;
        let password = key?;
        self.table.as_ref()?;
        self.is_open = true;
        self.problem = None;
        self.password = None;
        {
            let table = self.table.as_ref()?;
            Self::fill_open_keys(Some(table), &mut self.ring);
            self.ring.reserve(door.keys.len());
            for closed in &door.keys {
                let Some(key) = closed.open(&password) else {
                    // A file with one wrong key gives none of its keys.
                    Self::fill_open_keys(Some(table), &mut self.ring);
                    self.problem = Some(UNFIT);
                    return None;
                };
                if !table.lies_open(&closed.id) {
                    self.ring.push(Main {
                        kind: closed.kind,
                        retired: closed.retired,
                        key: Arc::new(key),
                    });
                }
            }
        }
        let fresh = self.fresh(random);
        let door_unchanged = self
            .ring
            .iter()
            .chain(&fresh)
            .map(|main| (main.key.id, main.retired))
            .eq(door.keys.iter().map(|one| (one.id, one.retired)));
        if !door_unchanged {
            door.fill_iter(&password, self.ring.iter().chain(&fresh));
        }
        self.password = Some(password);
        let lock = door.lock;
        let table = self.table.as_ref()?;
        let is_wide = table.needs_tidy(Some(lock), |id| self.knows(id));
        let existing_same =
            door_unchanged && table.doors.iter().find(|other| other.lock == lock) == Some(&door);
        if existing_same && !is_wide {
            return None;
        }
        let new = table.tidy_with_put(Some(door), Some(lock), |id| self.knows(id));
        if new.is_same(table) {
            return None;
        }
        Some(self.bring(new, fresh, is_wide, false))
    }

    /// `count`: so many files from [`Self::step`] are on the disk. The other ones failed. Returns true when a copy
    /// without a key can have one now.
    pub fn written(&mut self, count: usize) -> bool {
        let Some(Coming {
            table,
            fresh,
            is_old,
            writes,
            first,
        }) = self.coming.take()
        else {
            return false;
        };
        let is_done = count == writes;
        if is_done {
            self.table = Some(table);
        } else if count >= first {
            self.good = self.other();
        }
        if is_done {
            self.ring.extend(fresh);
        } else if !fresh.is_empty() && !is_old {
            // A key that lies on no disk closes no copy. The next unlock tries it again.
            self.problem = Some(NOT_WRITTEN);
        }
        if is_old {
            self.old_end = Some(if is_done {
                Older::Opened
            } else {
                Older::NotWritten
            });
        }
        is_old && is_done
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
    pub fn write(
        &mut self,
        key: Option<&lock::Key>,
        random: Random,
        out: &mut impl Outside,
    ) -> Result<(), String> {
        if self.table.is_none() {
            return Err(UNREADABLE.into());
        }
        if !self.is_ready() {
            return Err(BUSY.into());
        }
        let next_door_and_pw = match key {
            Some(_) => {
                if self.next.as_ref().and_then(|n| n.key.as_ref()).is_none() {
                    return Err(BUSY.into());
                }
                let next = self.next.take().ok_or(BUSY)?;
                let password = next.key.ok_or(BUSY)?;
                Some((next.door, password))
            }
            None => None,
        };
        let mut wide = self.table.clone().ok_or(UNREADABLE)?;
        let (mut fresh, mut new_password) = (Vec::new(), None);
        match (key, next_door_and_pw) {
            (Some(key), Some((next_door, password))) => {
                fresh = self.fresh(random);
                let mut door = Door {
                    lock: key.id(),
                    ..next_door
                };
                door.fill_iter(&password, self.ring.iter().chain(&fresh));
                wide.put(door);
                new_password = Some(password);
            }
            (None, _) => {
                let programs = self.ring.iter().filter(|main| main.kind == Kind::Programs);
                for main in programs {
                    if !wide.lies_open(&main.key.id) {
                        wide.open.push(main.key.clone());
                    }
                }
            }
            _ => unreachable!(),
        }
        self.write_table(wide, out)?;
        self.unused.extend(fresh.iter().map(|main| main.key.id));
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
        self.lock_id = protection_lock_id(&self.protection);
        self.password = new_password;
        self.is_open = true;
        match key {
            Some(_) => self.ring.extend(fresh),
            None => {
                Self::fill_open_keys(self.table.as_ref(), &mut self.ring);
                // The next start of the computer makes a key for the systems.
                self.problem = None;
            }
        }
        // The change is on the disk. After an error here the next unlock does the rest.
        if out
            .write(Name::LockCopy, &lock_file(&self.protection))
            .is_ok()
            && let Some(table) = &self.table
        {
            let new = table.tidy(self.lock(), |id| self.knows(id) || self.unused.contains(id));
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

fn protection_lock_id(protection: &Protection) -> Option<Id> {
    match protection {
        Protection::Password(key) => Some(key.id()),
        _ => None,
    }
}

fn lock_file(protection: &Protection) -> Vec<u8> {
    lock::encode(match protection {
        Protection::Password(key) => Some(key),
        _ => None,
    })
}
