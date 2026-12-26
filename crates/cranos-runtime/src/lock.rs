#![forbid(unsafe_code)]
//! The password of the lock screen and the state of the lock.
//!
//! The lock protects an open computer against a person who comes by. The password file holds a salt and the
//! result of PBKDF2 with HMAC-SHA256, never the password. A second file counts the wrong attempts, so an
//! attempt never writes the password file.
//!
//! The password also opens the keys of the saved memory, see [`crate::store_keys`]. These keys need a second
//! PBKDF2 with another salt, so the password file opens nothing on the disk.
//!
//! [`Screen`] holds the pages of the lock screen. The same screen sets, changes and removes the
//! password, so no other part of the system sees one.

use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::fmt::Write as _;

use sha2::{Digest, Sha256};

use cranos_boot_info::board_key::wipe;

use crate::block_volume::crc32_ieee;
use crate::store_keys::Older;

const KEY_MAGIC: &[u8; 8] = b"CRNLOCK1";
// A password file with this mark says that the person removed the password.
const OPEN_MAGIC: &[u8; 8] = b"CRNOPEN1";
const COUNT_MAGIC: &[u8; 8] = b"CRNTRYS1";
const KEY_LEN: usize = 8 + 4 + 16 + 32;
/// Byte length of an encoded password key file (`CRNLOCK1`).
pub const KEY_FILE_LEN: usize = KEY_LEN + 4;
/// Byte length of an encoded open-desktop file (`CRNOPEN1`).
pub const OPEN_FILE_LEN: usize = OPEN_MAGIC.len() + 4;
/// Byte length of an encoded attempts counter file (`CRNTRYS1`).
pub const ATTEMPTS_FILE_LEN: usize = COUNT_MAGIC.len() + 4 + 4;
// One check of a password takes this time on the computer that set it.
const CHECK_NS: u64 = 300_000_000;
// The lowest number for a slow computer.
const MIN_ROUNDS: u32 = 600_000;
// A file with a higher number would block the computer.
const MAX_ROUNDS: u32 = 50_000_000;
pub(crate) const ROUNDS: core::ops::RangeInclusive<u32> = 1..=MAX_ROUNDS;
/// The number of letters.
pub const MAX_PASSWORD: usize = 64;

type Hash = [u8; 32];

/// PBKDF2 in small steps, so the desktop goes on. Its memory is overwritten at the end.
#[derive(Clone)]
pub struct Derive {
    inner: Sha256,
    outer: Sha256,
    last: Hash,
    sum: Hash,
    left: u32,
}

impl Derive {
    pub fn new(password: &[u8], salt: &[u8], rounds: u32) -> Self {
        let mut key = [0u8; 64];
        if password.len() > 64 {
            key[..32].copy_from_slice(&Sha256::digest(password));
        } else {
            key[..password.len()].copy_from_slice(password);
        }
        let start = |pad: u8| Sha256::new_with_prefix(key.map(|byte| byte ^ pad));
        let mut derive = Self {
            inner: start(0x36),
            outer: start(0x5C),
            last: [0; 32],
            sum: [0; 32],
            left: rounds.max(1) - 1,
        };
        key.fill(0);
        // The result has one block of 32 bytes. Its number follows the salt.
        derive.last = derive.mac(&[salt, &1u32.to_be_bytes()]);
        derive.sum = derive.last;
        derive
    }

    fn mac(&self, parts: &[&[u8]]) -> Hash {
        let mut inner = self.inner.clone();
        parts.iter().for_each(|part| inner.update(part));
        self.outer
            .clone()
            .chain_update(inner.finalize())
            .finalize()
            .into()
    }

    /// Returns the result after the last round.
    pub fn step(&mut self, rounds: u32) -> Option<Hash> {
        for _ in 0..rounds.min(self.left) {
            self.last = self.mac(&[&self.last]);
            self.sum
                .iter_mut()
                .zip(self.last)
                .for_each(|(sum, last)| *sum ^= last);
        }
        self.left = self.left.saturating_sub(rounds);
        (self.left == 0).then_some(self.sum)
    }
}

impl Drop for Derive {
    fn drop(&mut self) {
        (self.inner, self.outer) = (Sha256::new(), Sha256::new());
        core::hint::black_box((&mut self.inner, &mut self.outer));
        wipe(&mut self.last);
        wipe(&mut self.sum);
    }
}

/// The number of rounds for a new password, from a sample of `rounds` that took `ns`.
pub fn rounds_for(rounds: u32, ns: u64) -> u32 {
    let wanted = u64::from(rounds) * CHECK_NS / ns.max(1);
    wanted.clamp(MIN_ROUNDS.into(), MAX_ROUNDS.into()) as u32
}

/// The hash of a password with its salt and its cost.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Key {
    rounds: u32,
    salt: [u8; 16],
    hash: Hash,
}

impl Key {
    pub fn new(salt: [u8; 16], rounds: u32, hash: Hash) -> Self {
        Self { rounds, salt, hash }
    }

    pub fn derive(&self, password: &str) -> Derive {
        Derive::new(password.as_bytes(), &self.salt, self.rounds)
    }

    pub fn rounds(&self) -> u32 {
        self.rounds
    }

    /// A number that belongs to this password file and to no other one.
    pub fn id(&self) -> [u8; 16] {
        let mut buf = [0u8; KEY_FILE_LEN];
        write_sealed_key(self, &mut buf);
        let hash = Sha256::digest(buf);
        core::array::from_fn(|at| hash[at])
    }

    /// Takes the same time for each wrong result.
    pub fn accepts(&self, hash: &Hash) -> bool {
        let differ = self
            .hash
            .iter()
            .zip(hash)
            .fold(0, |differ, (a, b)| differ | (a ^ b));
        core::hint::black_box(differ) == 0
    }

    fn decode(file: &[u8]) -> Option<Self> {
        let body = open(file, KEY_MAGIC, KEY_LEN)?;
        let rounds = u32::from_le_bytes(body[..4].try_into().ok()?);
        ROUNDS.contains(&rounds).then_some(Self {
            rounds,
            salt: body[4..20].try_into().ok()?,
            hash: body[20..].try_into().ok()?,
        })
    }
}

fn write_sealed_key(key: &Key, out: &mut [u8; KEY_FILE_LEN]) {
    out[..8].copy_from_slice(KEY_MAGIC);
    out[8..12].copy_from_slice(&key.rounds.to_le_bytes());
    out[12..28].copy_from_slice(&key.salt);
    out[28..60].copy_from_slice(&key.hash);
    let crc = crc32_ieee(&out[..60]);
    out[60..64].copy_from_slice(&crc.to_le_bytes());
}

fn open<'a>(file: &'a [u8], magic: &[u8; 8], len: usize) -> Option<&'a [u8]> {
    let (body, crc) = file.split_at_checked(len)?;
    (body.starts_with(magic) && crc == crc32_ieee(body).to_le_bytes()).then(|| &body[magic.len()..])
}

/// One file as the disk gives it.
pub enum File<'a> {
    Missing,
    Unreadable,
    Content(&'a [u8]),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Protection {
    /// The computer has no password.
    Open,
    Password(Key),
    /// A password exists, but no copy of it is good. No password opens this lock.
    Damaged,
}

/// Encodes the password file for `key` or open marker directly into `out`, returning written byte length.
pub fn encode_into(key: Option<&Key>, out: &mut [u8]) -> Option<usize> {
    match key {
        Some(key) => {
            let dst: &mut [u8; KEY_FILE_LEN] = out.get_mut(..KEY_FILE_LEN)?.try_into().ok()?;
            write_sealed_key(key, dst);
            Some(KEY_FILE_LEN)
        }
        None => {
            let dst: &mut [u8; OPEN_FILE_LEN] = out.get_mut(..OPEN_FILE_LEN)?.try_into().ok()?;
            dst[..8].copy_from_slice(OPEN_MAGIC);
            let crc = crc32_ieee(&dst[..8]);
            dst[8..12].copy_from_slice(&crc.to_le_bytes());
            Some(OPEN_FILE_LEN)
        }
    }
}

/// The password file for `key`, or the file of a computer without a password.
pub fn encode(key: Option<&Key>) -> Vec<u8> {
    let len = if key.is_some() {
        KEY_FILE_LEN
    } else {
        OPEN_FILE_LEN
    };
    let mut out = vec![0u8; len];
    let _ = encode_into(key, &mut out);
    out
}

/// The copy counts only when the file itself is damaged. A person removes the file to remove the lock.
pub fn protection(file: File, copy: File) -> Protection {
    let decode = |file| match file {
        File::Content(bytes) if open(bytes, OPEN_MAGIC, OPEN_MAGIC.len()).is_some() => {
            Some(Protection::Open)
        }
        File::Content(bytes) => Key::decode(bytes).map(Protection::Password),
        _ => None,
    };
    if matches!(file, File::Missing) {
        return Protection::Open;
    }
    decode(file)
        .or_else(|| decode(copy))
        .unwrap_or(Protection::Damaged)
}

/// Encodes the wrong-attempts counter directly into a fixed 16-byte stack buffer without allocating.
pub fn encode_attempts_into(count: u32, out: &mut [u8; ATTEMPTS_FILE_LEN]) {
    out[..8].copy_from_slice(COUNT_MAGIC);
    out[8..12].copy_from_slice(&count.to_le_bytes());
    let crc = crc32_ieee(&out[..12]);
    out[12..16].copy_from_slice(&crc.to_le_bytes());
}

/// The number of wrong attempts in a row.
pub fn encode_attempts(count: u32) -> Vec<u8> {
    let mut out = vec![0u8; ATTEMPTS_FILE_LEN];
    let dst: &mut [u8; ATTEMPTS_FILE_LEN] = out.as_mut_slice().try_into().expect("fixed size");
    encode_attempts_into(count, dst);
    out
}

/// A damaged file means that somebody changed it, or that a write broke off. It counts as many
/// attempts, so it gives no advantage.
pub fn decode_attempts(file: File) -> u32 {
    match file {
        File::Missing => 0,
        File::Unreadable => FREE_ATTEMPTS + 1,
        File::Content(bytes) => open(bytes, COUNT_MAGIC, 12)
            .and_then(|body| Some(u32::from_le_bytes(body.try_into().ok()?)))
            .unwrap_or(FREE_ATTEMPTS + 1),
    }
}

/// So many wrong attempts have no wait.
pub const FREE_ATTEMPTS: u32 = 5;
const SECOND: u64 = 1_000_000_000;
const LONGEST_WAIT: u64 = 15 * 60 * SECOND;
// A check waits for this time when the disk did not take the number of the attempt. A power cut then
// gives no fast attempts.
const UNSAVED_WAIT: u64 = 30 * SECOND;

/// The wait after `count` wrong attempts in a row.
pub fn wait_ns(count: u32) -> u64 {
    match count.checked_sub(FREE_ATTEMPTS) {
        None => 0,
        Some(more) => (30 * SECOND)
            .checked_shl(more.min(20))
            .map_or(LONGEST_WAIT, |wait| wait.min(LONGEST_WAIT)),
    }
}

/// The files of the lock and the keys behind the password. A write returns after the data is on the disk.
pub trait Disk {
    fn write_attempts(&mut self, count: u32) -> Result<(), String>;
    /// Replaces the password file and its copy.
    fn write_key(&mut self, key: Option<&Key>) -> Result<(), String>;
    /// A person typed the present password `key`. Nobody knows yet if it is right.
    fn typed(&mut self, _typed: &Typed, _key: &Key) {}
    /// The answer to [`Self::typed`].
    fn checked(&mut self, _right: bool) {}
    /// A person typed the new password for [`Self::write_key`]. It can still be wrong.
    fn typed_new(&mut self, _typed: &Typed, _rounds: u32) {}
    /// The keys behind the password are ready for [`Self::write_key`].
    fn is_ready(&mut self) -> bool {
        true
    }
    /// A person typed a password from before. The computer has another one now, or none.
    fn typed_old(&mut self, _typed: &Typed) {}
    /// The answer to [`Self::typed_old`]. `None`: the work goes on.
    fn old_end(&mut self) -> Option<Older> {
        Some(Older::Wrong)
    }
}

/// The letters of a password in the field. Their user can only make a key from them.
pub struct Typed<'a>(&'a Secret);

impl Typed<'_> {
    pub fn derive(&self, salt: &[u8; 16], rounds: u32) -> Derive {
        self.0.derive(salt, rounds)
    }
}

/// The work that opened the screen.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Task {
    /// Set a password on a computer without one.
    Set,
    Change,
    Remove,
    /// Open saved memory with a password from before.
    Old,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Page {
    // The password that opens the lock.
    Unlock,
    // The present password, before the person changes it.
    Current(Task),
    New,
    Again,
    // One real check of the new password, before the file changes.
    Check,
    // The password from before, see `Task::Old`.
    Old,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Press {
    Char(char),
    Backspace,
    Enter,
    Escape,
}

// Letters that leave the memory after their use.
#[derive(Default)]
struct Secret(Vec<char>);

impl Secret {
    fn push(&mut self, letter: char) {
        if self.0.capacity() == 0 {
            // A buffer that grows would leave a copy in the memory.
            self.0.reserve_exact(MAX_PASSWORD);
        }
        if self.0.len() < MAX_PASSWORD {
            self.0.push(letter);
        }
    }

    fn pop(&mut self) {
        if let Some(last) = self.0.last_mut() {
            *last = '\0';
            core::hint::black_box(last);
            self.0.pop();
        }
    }

    fn wipe(&mut self) {
        self.0.fill('\0');
        core::hint::black_box(&mut self.0);
        self.0.clear();
    }

    fn derive(&self, salt: &[u8; 16], rounds: u32) -> Derive {
        let mut bytes = [0u8; 4 * MAX_PASSWORD];
        let mut len = 0usize;
        for &letter in &self.0 {
            let mut tmp = [0u8; 4];
            let encoded = letter.encode_utf8(&mut tmp).as_bytes();
            bytes[len..len + encoded.len()].copy_from_slice(encoded);
            len += encoded.len();
        }
        let derive = Derive::new(&bytes[..len], salt, rounds);
        wipe(&mut bytes[..len]);
        core::hint::black_box(&mut bytes);
        derive
    }
}

impl Drop for Secret {
    fn drop(&mut self) {
        self.wipe();
    }
}

/// What the screen shows.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct View {
    pub title: &'static str,
    /// The text of the empty field. Without it the screen has no field.
    pub field: Option<&'static str>,
    /// The number of typed letters.
    pub letters: usize,
    pub message: String,
    /// The check of a password runs.
    pub busy: bool,
    /// The person can go back to the desktop.
    pub cancel: bool,
}

/// The lock and its screen. Each part of the system asks it before it shows a picture, takes a key or
/// answers a request.
pub struct Screen {
    protection: Protection,
    // `None` while the desktop is in use.
    page: Option<Page>,
    // The number of wrong attempts in a row.
    attempts: u32,
    // No attempt counts before this time.
    free_ns: u64,
    typed: Secret,
    // The new password until its repetition.
    first: Secret,
    // The salt and the cost of the next new password.
    seed: ([u8; 16], u32),
    fresh: Option<Key>,
    work: Option<Derive>,
    // The result of the check while it waits for the keys behind the password.
    answer: Option<Hash>,
    // The check begins at this time. 0 means that the disk has the number of the attempt.
    check_ns: u64,
    // The number of wrong passwords from before in a row, and the time of the next attempt. They have a count of
    // their own. A person who knows an older password must get no new attempts for the present one.
    old: (u32, u64),
    // The keys work on a password from before.
    old_runs: bool,
    message: &'static str,
}

impl Screen {
    pub const fn new() -> Self {
        Self {
            protection: Protection::Open,
            page: None,
            attempts: 0,
            free_ns: 0,
            typed: Secret(Vec::new()),
            first: Secret(Vec::new()),
            seed: ([0; 16], MAX_ROUNDS),
            fresh: None,
            work: None,
            answer: None,
            check_ns: 0,
            old: (0, 0),
            old_runs: false,
            message: "",
        }
    }

    /// The state after the start of the computer. The wait begins again, because a restart must give no
    /// new attempt.
    pub fn at_start(protection: Protection, attempts: u32, now_ns: u64) -> Self {
        let mut screen = Self {
            protection,
            attempts,
            free_ns: now_ns.saturating_add(wait_ns(attempts)),
            ..Self::new()
        };
        screen.lock();
        screen
    }

    /// The screen covers the desktop. Only it gets keys and clicks.
    pub fn is_shown(&self) -> bool {
        self.page.is_some()
    }

    pub fn is_locked(&self) -> bool {
        self.page == Some(Page::Unlock)
    }

    pub fn has_password(&self) -> bool {
        self.protection != Protection::Open
    }

    /// Without a password nobody could open the lock again, so such a desktop stays open.
    pub fn lock(&mut self) -> bool {
        if self.has_password() && !self.is_locked() {
            self.turn(Some(Page::Unlock), "");
        }
        self.is_locked()
    }

    /// Opens the page for `task`. `salt` and `rounds` belong to the new password.
    pub fn open(&mut self, task: Task, salt: [u8; 16], rounds: u32) {
        if self.is_shown() {
            return;
        }
        self.seed = (salt, rounds);
        let page = match (task, &self.protection) {
            (Task::Set | Task::Change, Protection::Open) => Page::New,
            (Task::Remove, Protection::Open) => return,
            (Task::Old, _) => Page::Old,
            _ => Page::Current(task),
        };
        self.turn(Some(page), "");
    }

    fn turn(&mut self, page: Option<Page>, message: &'static str) {
        self.typed.wipe();
        if page != Some(Page::Again) {
            self.first.wipe();
        }
        if page != Some(Page::Check) {
            self.fresh = None;
        }
        self.work = None;
        self.answer = None;
        self.old_runs = false;
        self.page = page;
        self.message = message;
    }

    fn wait(&self, now_ns: u64) -> u64 {
        match self.page {
            Some(Page::Unlock | Page::Current(_)) => self.free_ns.saturating_sub(now_ns),
            Some(Page::Old) => self.old.1.saturating_sub(now_ns),
            _ => 0,
        }
    }

    /// Takes a key from a keyboard of this computer.
    pub fn press(&mut self, press: Press, now_ns: u64, disk: &mut impl Disk) {
        match press {
            Press::Escape if self.typed.0.is_empty() => self.cancel(),
            Press::Escape => self.typed.wipe(),
            Press::Backspace => self.typed.pop(),
            Press::Char(letter) if !letter.is_control() => self.typed.push(letter),
            Press::Char(_) => {}
            Press::Enter => self.enter(now_ns, disk),
        }
    }

    /// Goes back to the desktop and changes nothing. A locked desktop stays locked.
    pub fn cancel(&mut self) {
        if !self.is_locked() {
            self.turn(None, "");
        }
    }

    pub fn enter(&mut self, now_ns: u64, disk: &mut impl Disk) {
        let Some(page) = self.page else { return };
        if self.typed.0.is_empty() || self.is_busy() || self.wait(now_ns) > 0 {
            return;
        }
        self.message = "";
        match page {
            Page::Unlock | Page::Current(_) => {
                let Protection::Password(key) = &self.protection else {
                    return;
                };
                let work = self.typed.derive(&key.salt, key.rounds);
                self.attempts = self.attempts.saturating_add(1);
                // The check begins after this write, so a power cut gives no new attempt. A disk that
                // takes no write must not lock the person out. The count then stays in memory, and the
                // check waits. The wait begins with the key, so a slow write is a part of it.
                self.check_ns = 0;
                if disk.write_attempts(self.attempts).is_err() {
                    self.check_ns = now_ns.saturating_add(UNSAVED_WAIT);
                    self.message =
                        "CranOS cannot save the number of attempts. Each attempt takes 30 seconds.";
                }
                disk.typed(&Typed(&self.typed), key);
                self.work = Some(work);
                self.typed.wipe();
            }
            Page::Old => {
                self.check_ns = 0;
                self.old.0 = self.old.0.saturating_add(1);
                disk.typed_old(&Typed(&self.typed));
                self.old_runs = true;
                self.typed.wipe();
            }
            Page::New => {
                self.first = core::mem::take(&mut self.typed);
                self.turn(Some(Page::Again), "");
            }
            Page::Again if self.typed.0 != self.first.0 => {
                self.turn(
                    Some(Page::New),
                    "The two passwords are different. Start again.",
                );
            }
            Page::Again | Page::Check => {
                self.check_ns = 0;
                self.work = Some(self.typed.derive(&self.seed.0, self.seed.1));
                if page == Page::Check {
                    disk.typed_new(&Typed(&self.typed), self.seed.1);
                }
                self.typed.wipe();
            }
        }
    }

    /// A check runs or waits for its begin.
    pub fn is_busy(&self) -> bool {
        self.work.is_some() || self.old_runs
    }

    /// The caller calls [`Self::work`] again soon.
    pub fn has_work(&self, now_ns: u64) -> bool {
        self.is_busy() && now_ns >= self.check_ns
    }

    /// The check of the password itself has ended. The next [`Self::work`] can only look at the keys.
    pub fn waits_for_keys(&self) -> bool {
        self.answer.is_some() || self.old_runs
    }

    /// Does a part of the check.
    pub fn work(&mut self, rounds: u32, now_ns: u64, disk: &mut impl Disk) {
        if !self.has_work(now_ns) {
            return;
        }
        if self.old_runs {
            if let Some(end) = disk.old_end() {
                self.old_ends(end, now_ns);
            }
            return;
        }
        if self.answer.is_none() {
            self.answer = self.work.as_mut().and_then(|work| work.step(rounds));
        }
        let (Some(page), Some(hash)) = (self.page, self.answer) else {
            return;
        };
        let accepted = match page {
            Page::Unlock | Page::Current(_) => {
                let accepted =
                    matches!(&self.protection, Protection::Password(key) if key.accepts(&hash));
                disk.checked(accepted);
                accepted
            }
            _ => self.fresh.as_ref().is_some_and(|key| key.accepts(&hash)),
        };
        // The next step writes the keys too.
        if accepted && matches!(page, Page::Check | Page::Current(Task::Remove)) && !disk.is_ready()
        {
            return;
        }
        (self.work, self.answer) = (None, None);
        match page {
            Page::Unlock | Page::Current(_) => {
                if !accepted {
                    self.free_ns = now_ns.saturating_add(wait_ns(self.attempts));
                    self.message = "Wrong password.";
                    return;
                }
                self.attempts = 0;
                self.free_ns = 0;
                // A disk that did not take the last number still has an older one. The next unlock with a
                // good disk removes it.
                if self.check_ns == 0 {
                    let _ = disk.write_attempts(0);
                }
                match page {
                    Page::Current(Task::Remove) => self.save(None, page, disk),
                    Page::Current(_) => self.turn(Some(Page::New), ""),
                    _ => self.turn(None, ""),
                }
            }
            Page::Again => {
                self.fresh = Some(Key::new(self.seed.0, self.seed.1, hash));
                let other = self.first.0.iter().any(|letter| !letter.is_ascii());
                self.turn(
                    Some(Page::Check),
                    if other {
                        "The password has letters that a US keyboard does not have."
                    } else {
                        ""
                    },
                );
            }
            Page::Check => match self.fresh.take_if(|key| key.accepts(&hash)) {
                Some(key) => self.save(Some(key), Page::New, disk),
                None => {
                    self.message =
                        "This is not the new password. Try again, or cancel to change nothing."
                }
            },
            Page::New | Page::Old => {}
        }
    }

    fn old_ends(&mut self, end: Older, now_ns: u64) {
        self.old_runs = false;
        match end {
            Older::Opened => {
                self.old = (0, 0);
                self.turn(None, "");
            }
            Older::Wrong => {
                self.old.1 = now_ns.saturating_add(wait_ns(self.old.0));
                self.message = "This password opens no saved memory.";
            }
            // The password was right.
            Older::NotWritten => {
                self.old.0 -= 1;
                self.message = "The boot disk took no change of the keys. Try again, or cancel.";
            }
            // Nobody checked the password.
            Older::Locked => {
                self.old.0 -= 1;
                self.message = "CranOS needs the present password first. Cancel, lock the screen and unlock it.";
            }
        }
    }

    // `back`: the page after an error of the disk.
    fn save(&mut self, key: Option<Key>, back: Page, disk: &mut impl Disk) {
        match disk.write_key(key.as_ref()) {
            Ok(()) => {
                self.protection = key.map_or(Protection::Open, Protection::Password);
                self.turn(None, "");
            }
            Err(_) => self.turn(
                Some(back),
                "The disk took no change of the password. Try again, or cancel.",
            ),
        }
    }

    /// Populates `out` with the current screen view, reusing `out.message` without allocating in steady state.
    pub fn write_view_into(&self, now_ns: u64, out: &mut View) {
        let Some(page) = self.page else {
            out.title = "";
            out.field = None;
            out.letters = 0;
            out.message.clear();
            out.busy = false;
            out.cancel = false;
            return;
        };
        let (title, field) = match page {
            Page::Unlock if self.protection == Protection::Damaged => {
                ("This computer is locked", None)
            }
            Page::Unlock => ("", Some("Password")),
            Page::Current(_) => ("Enter the present password", Some("Present password")),
            Page::New => ("Choose a password", Some("New password")),
            Page::Again => ("Enter the new password again", Some("New password")),
            Page::Check => ("Unlock with the new password", Some("New password")),
            Page::Old => (
                "Enter the password from before",
                Some("Password from before"),
            ),
        };
        let wait = self.wait(now_ns).div_ceil(SECOND);
        out.message.clear();
        match (field, wait) {
            (None, _) => out.message.push_str(
                "The password file is damaged. Start another system on this computer and remove the file \
                 EFI/cranos/LOCK.KEY from the EFI partition.",
            ),
            (_, 0) => out.message.push_str(self.message),
            (_, wait) => {
                if !self.message.is_empty() {
                    out.message.push_str(self.message);
                    out.message.push(' ');
                }
                out.message.push_str("Try again in ");
                if wait > 90 {
                    let _ = write!(out.message, "{} minutes.", wait.div_ceil(60));
                } else {
                    let _ = write!(out.message, "{wait} seconds.");
                }
            }
        }
        out.title = title;
        out.field = field;
        out.letters = self.typed.0.len();
        out.busy = self.is_busy();
        out.cancel = page != Page::Unlock;
    }

    pub fn view(&self, now_ns: u64) -> View {
        let mut view = View::default();
        self.write_view_into(now_ns, &mut view);
        view
    }
}

impl Default for Screen {
    fn default() -> Self {
        Self::new()
    }
}

/// What a remote caller can do while the desktop is locked. `trusted`: the caller has the token of this
/// computer. A token is a setting, so a computer without one trusts nobody.
pub fn remote_allowed(method: &str, path: &str, trusted: bool) -> bool {
    trusted || matches!((method, path), ("GET", "/health" | "/reboot"))
}
