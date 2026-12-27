use std::collections::BTreeMap;
use std::sync::atomic::{AtomicU64, Ordering};

use cranos_runtime::lock::{
    self, Derive, Disk, File, Key, Press, Protection, Screen, Task, Typed, protection,
};
use cranos_runtime::sealed::{self, MainKey, Save};
use cranos_runtime::store_keys::{
    Closed, Found, Id, Keys, Kind, Name, Older, Outside, State, Write,
};

use sha2::{Digest, Sha256};

type Files = BTreeMap<Name, Vec<u8>>;

const OLD: &str = "open sesame";
const NEW: &str = "tomorrow";

fn random(out: &mut [u8]) -> Result<(), &'static str> {
    static STATE: AtomicU64 = AtomicU64::new(1);
    for part in out.chunks_mut(8) {
        let number = STATE
            .fetch_add(1, Ordering::Relaxed)
            .wrapping_mul(0x9E37_79B9_7F4A_7C15);
        part.copy_from_slice(&number.to_le_bytes()[..part.len()]);
    }
    Ok(())
}

fn no_random(_: &mut [u8]) -> Result<(), &'static str> {
    Err("the processor repeats itself")
}

fn salt() -> [u8; 16] {
    let mut salt = [0; 16];
    random(&mut salt).unwrap();
    salt
}

#[derive(Clone, Copy, Debug, PartialEq)]
enum Cut {
    Before,
    Inside,
    Behind,
}

#[derive(Clone, Default)]
struct BootDisk {
    files: Files,
    writes: Vec<Name>,
    cut: Option<(usize, Cut)>,
    off: bool,
    retired: usize,
    unreadable: Vec<Name>,
}

impl BootDisk {
    fn file(&self, name: Name) -> File<'_> {
        match self.files.get(&name) {
            _ if self.unreadable.contains(&name) => File::Unreadable,
            Some(bytes) => File::Content(bytes),
            None => File::Missing,
        }
    }
}

impl Outside for BootDisk {
    fn write(&mut self, name: Name, data: &[u8]) -> Result<(), String> {
        if self.off {
            return Err("no power".into());
        }
        let cut = self
            .cut
            .filter(|(at, _)| *at == self.writes.len())
            .map(|(_, cut)| cut);
        self.writes.push(name);
        let len = match cut {
            Some(Cut::Before) => None,
            Some(Cut::Inside) => Some(data.len() / 2),
            _ => Some(data.len()),
        };
        if let Some(len) = len {
            self.files.insert(name, data[..len].to_vec());
        }
        self.off = cut.is_some();
        if self.off {
            Err("no power".into())
        } else {
            Ok(())
        }
    }

    fn retire(&mut self, board: &Id) -> Result<(), String> {
        assert_eq!(*board, BOARD);
        self.retired += 1;
        Ok(())
    }
}

const BOARD: Id = [9; 16];

fn board_key() -> Option<MainKey> {
    Some(MainKey {
        id: BOARD,
        key: sealed::Key::take(&mut [9; 32]),
    })
}

struct Hands {
    keys: Keys,
    disk: BootDisk,
    works: Vec<(u64, Derive)>,
    is_slow: bool,
    random: fn(&mut [u8]) -> Result<(), &'static str>,
}

impl Hands {
    fn run(&mut self) {
        if !self.is_slow {
            for (number, mut work) in self.works.drain(..) {
                let mut result = work.step(u32::MAX).unwrap();
                self.keys.derived(number, sealed::Key::take(&mut result));
            }
        }
        if let Some(writes) = self.keys.step(&self.random) {
            self.bring(writes);
        }
    }

    fn bring(&mut self, writes: Vec<Write>) {
        let count = writes
            .iter()
            .take_while(|(name, data)| self.disk.write(*name, data).is_ok())
            .count();
        self.keys.written(count);
    }
}

impl Disk for Hands {
    fn write_attempts(&mut self, _: u32) -> Result<(), String> {
        Ok(())
    }
    fn typed(&mut self, typed: &Typed, key: &Key) {
        self.works.extend(self.keys.typed(typed, key, salt()));
    }
    fn checked(&mut self, right: bool) {
        self.keys.checked(right);
    }
    fn typed_new(&mut self, typed: &Typed, rounds: u32) {
        self.works.push(self.keys.typed_new(typed, salt(), rounds));
    }
    fn is_ready(&mut self) -> bool {
        self.run();
        self.keys.is_ready()
    }
    fn typed_old(&mut self, typed: &Typed) {
        self.works.extend(self.keys.typed_old(typed));
    }
    fn old_end(&mut self) -> Option<Older> {
        self.run();
        self.keys.old_end()
    }
    fn write_key(&mut self, key: Option<&Key>) -> Result<(), String> {
        self.keys.write(key, &self.random, &mut self.disk)
    }
}

struct Computer {
    screen: Screen,
    hands: Hands,
}

impl Computer {
    fn start(files: &Files) -> Self {
        Self::start_with(BootDisk {
            files: files.clone(),
            ..BootDisk::default()
        })
    }

    fn start_with(disk: BootDisk) -> Self {
        let file = |name| disk.file(name);
        let lock = protection(file(Name::LockKey), file(Name::LockCopy));
        let keys = Keys::at_start(
            file(Name::StoreKey),
            file(Name::StoreCopy),
            &lock,
            board_key(),
        );
        let screen = Screen::at_start(lock, 0, 0);
        Self {
            screen,
            hands: Hands {
                keys,
                disk,
                works: Vec::new(),
                is_slow: false,
                random,
            },
        }
    }

    fn enter(&mut self, text: &str) {
        text.chars()
            .for_each(|letter| self.screen.press(Press::Char(letter), 0, &mut self.hands));
        self.screen.press(Press::Enter, 0, &mut self.hands);
        while self.screen.has_work(0) {
            self.screen.work(1, 0, &mut self.hands);
        }
        self.hands.run();
    }

    fn unlock(mut self, password: &str) -> Self {
        self.enter(password);
        assert!(
            !self.screen.is_shown(),
            "'{password}' does not open the desktop"
        );
        self
    }

    fn change(&mut self, old: &str, new: &str) {
        let task = if new.is_empty() {
            Task::Remove
        } else {
            Task::Change
        };
        self.screen.open(task, salt(), 2);
        if !old.is_empty() {
            self.enter(old);
        }
        if !new.is_empty() {
            (0..3).for_each(|_| self.enter(new));
        }
    }

    fn type_old(&mut self, password: &str) -> bool {
        self.screen.open(Task::Old, salt(), 2);
        self.enter(password);
        !self.screen.is_shown()
    }

    fn files(&self) -> Files {
        self.hands.disk.files.clone()
    }

    fn password<'a>(files: &Files, old: &'a str, new: &'a str) -> &'a str {
        let opens = |password: &str| {
            let mut one = Self::start(files);
            if !password.is_empty() && one.screen.is_locked() {
                one.enter(password);
            }
            // A computer without a password has nothing to type.
            !one.screen.is_locked() && one.screen.has_password() != password.is_empty()
        };
        match (opens(old), opens(new)) {
            (true, false) => old,
            (false, true) => new,
            both => panic!("the passwords '{old}' and '{new}' open the computer: {both:?}"),
        }
    }

    fn start_and_unlock(files: &Files, password: &str) -> Self {
        let computer = Self::start(files);
        if password.is_empty() {
            computer
        } else {
            computer.unlock(password)
        }
    }

    fn save(&self, kind: Kind) -> Copy {
        let main = self
            .hands
            .keys
            .for_save(kind)
            .unwrap()
            .expect("the copy lies open");
        Copy(
            Save::new(main, &random)
                .unwrap()
                .finish("program", b"about", &[])
                .unwrap(),
        )
    }

    fn opens(&self, copy: &Copy) -> bool {
        self.why_not(copy).is_none()
    }

    fn why_not(&self, copy: &Copy) -> Option<Closed> {
        let opened = self.hands.keys.open("program", &copy.0);
        opened.map(|open| assert_eq!(open.about, b"about")).err()
    }
}

struct Copy(Vec<u8>);

fn thief_opens(files: &Files, lock: Option<&Vec<u8>>, password: &str, copy: &Copy) -> bool {
    let mut files = files.clone();
    for name in [Name::LockKey, Name::LockCopy] {
        match lock {
            Some(lock) => files.insert(name, lock.clone()),
            None => files.remove(&name),
        };
    }
    let mut computer = Computer::start(&files);
    if !password.is_empty() {
        computer.enter(password);
    }
    computer.opens(copy)
}

fn with_password() -> (Files, Copy, Copy) {
    let mut computer = Computer::start(&Files::new());
    computer.change("", OLD);
    let (program, system) = (computer.save(Kind::Programs), computer.save(Kind::Systems));
    (computer.files(), program, system)
}

fn cut_everywhere(
    files: &Files,
    act: impl Fn(&mut Computer),
    check: impl Fn(&Files, &str),
) -> usize {
    let begin = |cut| {
        let mut computer = Computer::start_with(BootDisk {
            files: files.clone(),
            cut,
            ..BootDisk::default()
        });
        act(&mut computer);
        computer
    };
    let whole = begin(None);
    check(&whole.files(), "no cut");
    let count = whole.hands.disk.writes.len();
    for (at, write) in whole.hands.disk.writes.iter().enumerate() {
        for cut in [Cut::Before, Cut::Inside, Cut::Behind] {
            let name = format!("{cut:?} write {at}, {write:?}");
            let computer = begin(Some((at, cut)));
            assert!(computer.hands.disk.off, "{name}");
            check(&computer.files(), &name);
        }
    }
    count
}

#[test]
fn a_password_closes_new_copies() {
    let (files, program, system) = with_password();
    let computer = Computer::start(&files);
    assert_eq!(computer.hands.keys.state(), State::Locked);
    assert_eq!(computer.why_not(&program), Some(Closed::Later));
    assert!(computer.hands.keys.for_save(Kind::Programs).is_err());
    let computer = computer.unlock(OLD);
    assert!(computer.opens(&program) && computer.opens(&system));
    assert_eq!(
        computer.hands.disk.writes,
        [],
        "a usual unlock writes no key"
    );
    // The two kinds have two keys, and each key has a number.
    assert_ne!(sealed::key_id(&program.0), sealed::key_id(&system.0));
    // The disk alone opens nothing, also without the file of the lock.
    assert!(!thief_opens(&files, None, "", &program) && !thief_opens(&files, None, "", &system));
}

#[test]
fn the_next_kernel_gets_only_the_key_of_the_firmware() {
    let (files, program, system) = with_password();
    let mut computer = Computer::start_and_unlock(&files, OLD);
    assert!(computer.opens(&program) && computer.opens(&system));
    assert!(
        computer.hands.keys.leave().is_none(),
        "a key behind the password goes to the next kernel"
    );
    assert!(!computer.opens(&program) && !computer.opens(&system));
    assert!(
        [Kind::Programs, Kind::Systems].iter().all(|&kind| computer
            .hands
            .keys
            .for_save(kind)
            .is_err())
    );

    let mut open = Computer::start(&Files::new());
    let system = open.save(Kind::Systems);
    let key = open.hands.keys.leave();
    assert!(!open.opens(&system) && open.hands.keys.for_save(Kind::Systems).is_err());
    open.hands.keys = Keys::at_start(File::Missing, File::Missing, &Protection::Open, key);
    assert!(open.opens(&system));
}

#[test]
fn a_wrong_password_opens_nothing_and_writes_nothing() {
    let (files, program, _) = with_password();
    let mut computer = Computer::start(&files);
    computer.enter("sesame");
    assert!(computer.screen.is_locked() && !computer.opens(&program));
    assert_eq!(
        (computer.hands.keys.state(), computer.files() == files),
        (State::Locked, true)
    );
    assert_eq!(computer.hands.disk.writes, []);
    // A right result of the second calculation without the word of the lock opens nothing either.
    computer.hands.is_slow = true;
    computer.enter("sesam");
    computer.enter(OLD);
    assert_eq!(computer.hands.keys.state(), State::Opening);
    assert!(!computer.opens(&program));
    computer.hands.is_slow = false;
    computer.hands.run();
    assert!(computer.opens(&program));
}

#[test]
fn a_power_cut_during_the_first_password_leaves_a_whole_state() {
    let count = cut_everywhere(
        &Files::new(),
        |computer| computer.change("", NEW),
        |files, name| {
            let password = Computer::password(files, "", NEW);
            let computer = Computer::start_and_unlock(files, password);
            assert_eq!(computer.hands.keys.state(), State::Ready, "{name}");
            if password == NEW {
                assert!(computer.opens(&computer.save(Kind::Programs)), "{name}");
                assert!(computer.opens(&computer.save(Kind::Systems)), "{name}");
            }
        },
    );
    assert_eq!(
        count, 5,
        "two files of the store and three writes of the lock"
    );
}

#[test]
fn a_power_cut_during_a_change_keeps_all_copies() {
    let (files, program, system) = with_password();
    let old_lock = files[&Name::LockKey].clone();
    let count = cut_everywhere(
        &files,
        |computer| {
            computer.enter(OLD);
            computer.change(OLD, NEW);
        },
        |files, name| {
            let password = Computer::password(files, OLD, NEW);
            let computer = Computer::start_and_unlock(files, password);
            assert!(
                computer.opens(&program) && computer.opens(&system),
                "{name}: '{password}' opens no copy"
            );
            if password == NEW {
                // The unlock after the cut takes the rest of the old password away.
                assert!(
                    !thief_opens(&computer.files(), Some(&old_lock), OLD, &program),
                    "{name}"
                );
            }
            // The next start needs nothing more.
            let again = Computer::start_and_unlock(&computer.files(), password);
            assert!(
                again.opens(&program) && again.hands.disk.writes.is_empty(),
                "{name}"
            );
        },
    );
    assert_eq!(count, 7);
}

#[test]
fn a_change_of_the_password_writes_no_copy_and_makes_no_key() {
    let (files, program, _) = with_password();
    let mut computer = Computer::start(&files).unlock(OLD);
    computer.change(OLD, NEW);
    let new = computer.save(Kind::Programs);
    assert_eq!(sealed::key_id(&new.0), sealed::key_id(&program.0));
    assert_eq!(
        computer
            .hands
            .disk
            .writes
            .iter()
            .filter(|name| **name == Name::LockKey)
            .count(),
        1
    );
}

#[test]
fn a_power_cut_during_a_removal_keeps_the_programs() {
    let (files, program, system) = with_password();
    let count = cut_everywhere(
        &files,
        |computer| {
            computer.enter(OLD);
            computer.change(OLD, "");
        },
        |files, name| {
            let password = Computer::password(files, OLD, "");
            let computer = Computer::start_and_unlock(files, password);
            assert!(
                computer.opens(&program),
                "{name}: '{password}' does not open the program"
            );
            // The key of the systems never lies open.
            assert!(!thief_opens(files, None, "", &system), "{name}");
            assert_eq!(computer.opens(&system), !password.is_empty(), "{name}");
        },
    );
    assert_eq!(count, 7);
}

#[test]
fn a_key_that_retired_closes_no_new_copy() {
    let (files, program, _) = with_password();
    let mut computer = Computer::start(&files).unlock(OLD);
    computer.change(OLD, "");
    let files = computer.files();
    assert!(
        thief_opens(&files, None, "", &program),
        "the kept programs open without the password"
    );
    cut_everywhere(
        &files,
        |computer| computer.change("", NEW),
        |files, name| {
            let password = Computer::password(files, "", NEW);
            let computer = Computer::start_and_unlock(files, password);
            assert!(
                computer.opens(&program),
                "{name}: '{password}' does not open the program"
            );
            if password == NEW {
                let new = computer.save(Kind::Programs);
                assert_ne!(sealed::key_id(&new.0), sealed::key_id(&program.0), "{name}");
                assert!(!thief_opens(&computer.files(), None, "", &new), "{name}");
                assert!(
                    !thief_opens(&computer.files(), None, "", &program),
                    "{name}: the old key still lies open"
                );
            }
        },
    );
}

#[test]
fn nobody_brings_a_key_that_retired_back_without_the_password() {
    // One door: its lock, its salt, its cost and the number of its keys. Then the keys: kind, number, closed key.
    const KEYS: usize = 8 + 2 + 2 + 16 + 16 + 4 + 2;
    const ROW: usize = 1 + 16 + 48;
    const LAY_OPEN: u8 = 2;
    let (files, program, _) = with_password();
    let mut computer = Computer::start(&files).unlock(OLD);
    computer.change(OLD, "");
    computer.change("", NEW);
    let files = computer.files();
    let old = sealed::key_id(&program.0).unwrap();
    let new = sealed::key_id(&computer.save(Kind::Programs).0).unwrap();
    let whole = &files[&Name::StoreKey];
    assert_eq!((whole.len() - KEYS - 32) % ROW, 0);
    let rows: Vec<[u8; ROW]> = whole[KEYS..whole.len() - 32]
        .chunks(ROW)
        .map(|row| row.try_into().unwrap())
        .collect();
    assert!(
        rows.iter()
            .any(|row| row[1..17] == old && row[0] & LAY_OPEN != 0)
    );
    let changed = |change: &dyn Fn(&mut Vec<[u8; ROW]>)| {
        let mut rows = rows.clone();
        change(&mut rows);
        let count = (rows.len() as u16).to_le_bytes();
        let mut file = [&whole[..KEYS - 2], &count, &rows.concat()].concat();
        file.extend_from_slice(&Sha256::digest(&file));
        let mut files = files.clone();
        files.insert(Name::StoreKey, file.clone());
        files.insert(Name::StoreCopy, file);
        Computer::start(&files).unlock(NEW)
    };
    let same = changed(&|_| ());
    assert!(same.opens(&program) && sealed::key_id(&same.save(Kind::Programs).0) == Some(new));
    let clear = |rows: &mut Vec<[u8; ROW]>| rows.iter_mut().for_each(|row| row[0] &= !LAY_OPEN);
    let without_new = |rows: &mut Vec<[u8; ROW]>| rows.retain(|row| row[1..17] != new);
    let both = |rows: &mut Vec<[u8; ROW]>| {
        clear(rows);
        without_new(rows);
    };
    for change in [&clear as &dyn Fn(&mut Vec<_>), &both] {
        let computer = changed(change);
        for kind in [Kind::Programs, Kind::Systems] {
            assert!(
                computer.hands.keys.for_save(kind).is_err(),
                "CranOS uses a key of a changed file"
            );
        }
        assert!(
            computer.hands.disk.writes.is_empty(),
            "CranOS overwrites the file"
        );
    }
    // Without the new key CranOS makes another one.
    let id = sealed::key_id(&changed(&without_new).save(Kind::Programs).0).unwrap();
    assert!(id != old && id != new);
}

#[test]
fn a_password_from_an_older_cranos_gets_keys_at_the_first_unlock() {
    let (mut files, ..) = with_password();
    files.retain(|name, _| matches!(name, Name::LockKey | Name::LockCopy));
    let count = cut_everywhere(
        &files,
        |computer| computer.enter(OLD),
        |files, name| {
            let computer = Computer::start(files).unlock(OLD);
            let copy = computer.save(Kind::Programs);
            assert!(
                Computer::start(&computer.files()).unlock(OLD).opens(&copy),
                "{name}"
            );
        },
    );
    assert_eq!(count, 2);
}

#[test]
fn an_older_cranos_that_changed_the_password_takes_no_key_away() {
    let (files, program, _) = with_password();
    // An older CranOS knows only the file of the lock.
    let other = with_password().0;
    let mut mixed = files.clone();
    mixed.extend([Name::LockKey, Name::LockCopy].map(|name| (name, other[&name].clone())));
    let computer = Computer::start(&mixed).unlock(OLD);
    assert_eq!(computer.why_not(&program), Some(Closed::NoKey));
    let new = computer.save(Kind::Programs);
    // The keys behind the older password are still there.
    let after = computer.files();
    assert!(thief_opens(
        &after,
        Some(&files[&Name::LockKey]),
        OLD,
        &program
    ));
    assert!(Computer::start(&after).unlock(OLD).opens(&new));
}

#[test]
fn a_removed_lock_file_leaves_the_keys_closed() {
    let (mut files, program, _) = with_password();
    // The person forgot the password and removes the file with another system.
    files.remove(&Name::LockKey);
    let mut computer = Computer::start(&files);
    assert!(!computer.screen.is_locked());
    assert_eq!(computer.why_not(&program), Some(Closed::NoKey));
    computer.change("", NEW);
    let after = computer.files();
    let lock = with_password_of(&files);
    assert!(
        thief_opens(&after, Some(&lock), OLD, &program),
        "the old password is worth nothing now"
    );
}

fn with_password_of(files: &Files) -> Vec<u8> {
    files[&Name::LockCopy].clone()
}

#[test]
fn one_good_file_is_enough() {
    let (files, program, _) = with_password();
    for bad in [Name::StoreKey, Name::StoreCopy] {
        let whole = files[&bad].clone();
        let mut wrongs: Vec<Vec<u8>> = (0..whole.len())
            .step_by(7)
            .map(|len| whole[..len].to_vec())
            .collect();
        wrongs.extend((0..whole.len()).step_by(5).map(|at| {
            let mut wrong = whole.clone();
            wrong[at] ^= 0x10;
            wrong
        }));
        wrongs.push([&whole[..], &[0]].concat());
        for wrong in wrongs {
            let mut files = files.clone();
            files.insert(bad, wrong);
            let computer = Computer::start(&files).unlock(OLD);
            assert!(computer.opens(&program) && computer.hands.disk.writes.is_empty());
        }
        // The next change begins with the bad file. A cut in it leaves the good one.
        let mut files = files.clone();
        files.insert(bad, whole[..9].to_vec());
        cut_everywhere(
            &files,
            |computer| {
                computer.enter(OLD);
                computer.change(OLD, NEW);
            },
            |files, name| {
                let password = Computer::password(files, OLD, NEW);
                assert!(
                    Computer::start_and_unlock(files, password).opens(&program),
                    "{bad:?} was bad, {name}"
                );
            },
        );
    }
}

#[test]
fn missing_files_make_new_keys_and_open_no_old_copy() {
    let (mut files, program, _) = with_password();
    files.remove(&Name::StoreKey);
    files.insert(Name::StoreCopy, vec![1, 2, 3]);
    let computer = Computer::start(&files).unlock(OLD);
    assert!(!computer.opens(&program));
    let new = computer.save(Kind::Programs);
    assert!(Computer::start(&computer.files()).unlock(OLD).opens(&new));
}

#[test]
fn a_disk_without_an_answer_gets_no_new_keys() {
    let (files, program, _) = with_password();
    let disk = BootDisk {
        files: files.clone(),
        unreadable: vec![Name::StoreKey, Name::StoreCopy],
        ..BootDisk::default()
    };
    let mut computer = Computer::start_with(disk).unlock(OLD);
    assert_eq!(computer.hands.keys.state(), State::Ready);
    assert_eq!(computer.why_not(&program), Some(Closed::Unreadable));
    assert!(computer.hands.keys.for_save(Kind::Programs).is_err());
    computer.change(OLD, NEW);
    assert!(
        computer.screen.is_shown(),
        "the change of the password would lose the keys"
    );
    assert!(computer.files() == files);
    // The person tries it again. The disk still gives no answer, and then it does.
    let read_again = |computer: &mut Computer| {
        let Hands { keys, disk, .. } = &mut computer.hands;
        keys.read_again(disk.file(Name::StoreKey), disk.file(Name::StoreCopy));
    };
    read_again(&mut computer);
    assert_eq!(computer.why_not(&program), Some(Closed::Unreadable));
    computer.hands.disk.unreadable.clear();
    read_again(&mut computer);
    assert_eq!(computer.why_not(&program), Some(Closed::Later));
    computer.screen.cancel();
    assert!(computer.screen.lock());
    let computer = computer.unlock(OLD);
    assert!(computer.opens(&program) && computer.files() == files);
    // With one good file the other one can stay away.
    let disk = BootDisk {
        files,
        unreadable: vec![Name::StoreKey],
        ..BootDisk::default()
    };
    assert!(Computer::start_with(disk).unlock(OLD).opens(&program));
}

#[test]
fn a_full_disk_changes_nothing() {
    let (files, program, _) = with_password();
    for at in 0..4 {
        let mut computer = Computer::start(&files).unlock(OLD);
        computer.hands.disk.cut = Some((at, Cut::Before));
        computer.change(OLD, NEW);
        assert!(computer.screen.is_shown(), "write {at}");
        // The person tries it again with another password, and the disk has space now.
        (computer.hands.disk.cut, computer.hands.disk.off) = (None, false);
        (0..3).for_each(|_| computer.enter("third"));
        assert!(!computer.screen.is_shown(), "write {at}");
        assert!(
            Computer::start(&computer.files())
                .unlock("third")
                .opens(&program),
            "write {at}"
        );
    }
}

#[test]
fn a_failed_first_password_leaves_no_door() {
    let sizes = |files: &Files| [Name::StoreKey, Name::StoreCopy].map(|name| files[&name].len());
    let mut computer = Computer::start(&Files::default());
    computer.change("", NEW);
    let wanted = sizes(&computer.files());
    for at in 0..4 {
        let mut computer = Computer::start(&Files::default());
        for _ in 0..2 {
            computer.hands.disk.cut = Some((computer.hands.disk.writes.len() + at, Cut::Before));
            computer.change("", OLD);
            assert!(computer.screen.is_shown(), "write {at}");
            (computer.hands.disk.cut, computer.hands.disk.off) = (None, false);
            computer.screen.cancel();
        }
        computer.change("", NEW);
        assert_eq!(sizes(&computer.files()), wanted, "write {at}");
        let program = computer.save(Kind::Programs);
        assert!(
            Computer::start_and_unlock(&computer.files(), NEW).opens(&program),
            "write {at}"
        );
    }
}

#[test]
fn a_change_waits_for_the_keys() {
    let (files, program, _) = with_password();
    let mut computer = Computer::start(&files).unlock(OLD);
    computer.screen.open(Task::Change, salt(), 2);
    (0..3).for_each(|turn| computer.enter([OLD, NEW, NEW][turn]));
    computer.hands.is_slow = true;
    NEW.chars().for_each(|letter| {
        computer
            .screen
            .press(Press::Char(letter), 0, &mut computer.hands)
    });
    computer.screen.press(Press::Enter, 0, &mut computer.hands);
    (0..100).for_each(|_| computer.screen.work(1, 0, &mut computer.hands));
    assert!(computer.screen.waits_for_keys() && computer.hands.disk.writes.is_empty());
    computer.hands.is_slow = false;
    computer.screen.work(1, 0, &mut computer.hands);
    assert!(!computer.screen.is_shown());
    assert!(
        Computer::start(&computer.files())
            .unlock(NEW)
            .opens(&program)
    );
}

#[test]
fn a_bad_source_of_random_numbers_makes_no_key() {
    let mut computer = Computer::start(&Files::new());
    computer.hands.random = no_random;
    computer.change("", OLD);
    assert!(!computer.screen.is_shown(), "the lock needs no such key");
    assert_eq!(
        computer.hands.keys.for_save(Kind::Programs).err(),
        Some("the processor repeats itself")
    );
    // The next unlock makes the keys.
    let computer = Computer::start(&computer.files()).unlock(OLD);
    let copy = computer.save(Kind::Programs);
    assert!(Computer::start(&computer.files()).unlock(OLD).opens(&copy));
}

#[test]
fn a_key_that_reached_no_disk_closes_no_copy() {
    let (mut files, ..) = with_password();
    files.retain(|name, _| matches!(name, Name::LockKey | Name::LockCopy));
    for at in 0..2 {
        let disk = BootDisk {
            files: files.clone(),
            cut: Some((at, Cut::Before)),
            ..BootDisk::default()
        };
        let computer = Computer::start_with(disk).unlock(OLD);
        assert!(
            computer.hands.keys.for_save(Kind::Programs).is_err(),
            "write {at}"
        );
    }
}

#[test]
fn a_fast_result_waits_for_the_word_of_the_lock() {
    let (files, program, _) = with_password();
    let mut computer = Computer::start(&files);
    OLD.chars().for_each(|letter| {
        computer
            .screen
            .press(Press::Char(letter), 0, &mut computer.hands)
    });
    computer.screen.press(Press::Enter, 0, &mut computer.hands);
    computer.hands.run();
    assert_eq!(computer.hands.keys.state(), State::Locked);
    assert!(!computer.opens(&program));
    computer.screen.work(u32::MAX, 0, &mut computer.hands);
    computer.hands.run();
    assert!(computer.opens(&program));
}

#[test]
fn a_file_of_another_password_opens_nothing_and_stays() {
    let (files, program, _) = with_password();
    // Somebody gave the lock another password under the same number. The file of the store does not fit.
    let Protection::Password(key) =
        protection(File::Content(&files[&Name::LockKey]), File::Missing)
    else {
        panic!()
    };
    let mut keys = Keys::at_start(
        File::Content(&files[&Name::StoreKey]),
        File::Missing,
        &Protection::Password(key.clone()),
        None,
    );
    struct Other<'a>(&'a mut Keys, Option<(u64, Derive)>);
    impl Disk for Other<'_> {
        fn write_attempts(&mut self, _: u32) -> Result<(), String> {
            Ok(())
        }
        fn write_key(&mut self, _: Option<&Key>) -> Result<(), String> {
            Ok(())
        }
        fn typed(&mut self, typed: &Typed, key: &Key) {
            self.1 = self.0.typed(typed, key, [0; 16]);
        }
    }
    let mut other = Other(&mut keys, None);
    let mut screen = Screen::at_start(Protection::Password(key), 0, 0);
    screen.press(Press::Char('x'), 0, &mut other);
    screen.press(Press::Enter, 0, &mut other);
    let (number, mut work) = other.1.unwrap();
    keys.checked(true);
    keys.derived(number, sealed::Key::take(&mut work.step(u32::MAX).unwrap()));
    assert!(keys.step(&random).is_none(), "CranOS overwrites the file");
    assert!(matches!(
        keys.find(&sealed::key_id(&program.0).unwrap()),
        Found::Nothing
    ));
    assert!(keys.for_save(Kind::Programs).is_err());
}

#[test]
fn the_first_password_takes_the_key_of_the_firmware_away() {
    let mut computer = Computer::start(&Files::new());
    let system = computer.save(Kind::Systems);
    assert_eq!(sealed::key_id(&system.0), Some(BOARD));
    assert!(
        computer
            .hands
            .keys
            .for_save(Kind::Programs)
            .is_ok_and(|key| key.is_none()),
        "the programs lie open"
    );
    computer.change("", OLD);
    assert!(computer.hands.disk.retired == 1 && computer.hands.keys.has_old_system());
    assert_eq!(computer.why_not(&system), Some(Closed::NoKey));
    computer.hands.keys.old_system_left();
    computer.change(OLD, NEW);
    assert!(computer.opens(&computer.save(Kind::Systems)));
    computer.change(NEW, "");
    assert!(computer.hands.disk.retired == 1 && !computer.hands.keys.has_old_system());
    // The loader makes the next key at the next start.
    assert!(computer.hands.keys.for_save(Kind::Systems).is_err());
    assert!(
        computer
            .hands
            .keys
            .for_save(Kind::Programs)
            .is_ok_and(|key| key.is_none())
    );
    assert!(
        Computer::start(&computer.files())
            .hands
            .keys
            .for_save(Kind::Systems)
            .is_ok()
    );
    // A computer with a password uses no key without one.
    let locked = Computer::start(&with_password().0);
    assert_eq!(locked.why_not(&system), Some(Closed::Later));
    assert_eq!(locked.unlock(OLD).why_not(&system), Some(Closed::NoKey));
    let names = [
        Name::StoreCopy,
        Name::StoreKey,
        Name::LockCopy,
        Name::LockKey,
        Name::LockCopy,
    ];
    assert_eq!(computer.hands.disk.writes[..5], names);
    let _ = lock::encode(None);
}

fn without_lock(files: &Files) -> Files {
    let mut files = files.clone();
    files.remove(&Name::LockKey).unwrap();
    files
}

fn two_old_doors(present: &str) -> (Files, [Copy; 2], Vec<u8>) {
    let (files, first, _) = with_password();
    let lock = files[&Name::LockKey].clone();
    let mut computer = Computer::start(&without_lock(&files));
    computer.change("", "second");
    let second = computer.save(Kind::Programs);
    let mut computer = Computer::start(&without_lock(&computer.files()));
    if !present.is_empty() {
        computer.change("", present);
    }
    let files = computer.files();
    assert!(!computer.opens(&first) && !computer.opens(&second));
    (files, [first, second], lock)
}

fn id(copy: &Copy) -> Id {
    sealed::key_id(&copy.0).unwrap()
}

#[test]
fn a_password_from_before_opens_the_kept_programs() {
    for present in ["", NEW] {
        let (files, [first, second], lock) = two_old_doors(present);
        let mut computer = Computer::start_and_unlock(&files, present);
        assert!(thief_opens(&files, Some(&lock), OLD, &first));
        let own = (!present.is_empty()).then(|| computer.save(Kind::Programs));
        assert!(
            [&first, &second]
                .iter()
                .all(|copy| computer.hands.keys.is_behind_old(&id(copy))),
            "{present}"
        );
        // One password opens its own programs and no other ones.
        assert!(
            computer.type_old(OLD),
            "{present}: {:?}",
            computer.screen.view(0)
        );
        let is_open = thief_opens(&computer.files(), Some(&lock), OLD, &first);
        assert_eq!(
            is_open,
            present.is_empty(),
            "the door for the older password is still there"
        );
        assert!(computer.opens(&first) && !computer.opens(&second));
        assert!(
            !computer.hands.keys.is_behind_old(&id(&first))
                && computer.hands.keys.is_behind_old(&id(&second))
        );
        let mut computer = Computer::start_and_unlock(&computer.files(), present);
        assert!(computer.opens(&first) && !computer.opens(&second));
        assert!(computer.type_old("second"));
        let files = computer.files();
        let mut computer = Computer::start_and_unlock(&files, present);
        assert!(
            computer.opens(&first)
                && computer.opens(&second)
                && own.iter().all(|copy| computer.opens(copy))
        );
        // No door is left for an older password, and its key closes no new copy.
        for old in [OLD, "second"] {
            assert!(!computer.type_old(old));
            computer.screen.cancel();
        }
        if present.is_empty() {
            computer.change("", NEW);
        }
        let new = computer.save(Kind::Programs);
        assert!(
            id(&new) != id(&first) && id(&new) != id(&second),
            "an older key closes a new copy"
        );
        let computer = Computer::start_and_unlock(&computer.files(), NEW);
        assert!(computer.opens(&first) && computer.opens(&second) && computer.opens(&new));
        assert!(!thief_opens(&computer.files(), None, "", &first));
    }
}

#[test]
fn one_password_from_before_can_open_two_doors() {
    let (files, first, _) = with_password();
    let mut computer = Computer::start(&without_lock(&files));
    computer.change("", OLD);
    let second = computer.save(Kind::Programs);
    let mut computer = Computer::start(&without_lock(&computer.files()));
    computer.change("", NEW);
    assert!(computer.type_old(OLD));
    let computer = Computer::start_and_unlock(&computer.files(), NEW);
    assert!(computer.opens(&first) && computer.opens(&second));
}

#[test]
fn a_wrong_password_from_before_changes_nothing_and_waits_like_the_lock() {
    for present in ["", NEW] {
        let (files, [first, _], _) = two_old_doors(present);
        let mut computer = Computer::start_and_unlock(&files, present);
        let files = computer.files();
        computer.hands.disk.writes.clear();
        // Also the present password is a wrong one here.
        for guess in ["a", "b", "c", "d", NEW] {
            assert!(!computer.type_old(guess));
            assert!(
                computer
                    .screen
                    .view(0)
                    .message
                    .contains("opens no saved memory"),
                "{:?}",
                computer.screen.view(0)
            );
        }
        assert!(
            computer.files() == files
                && computer.hands.disk.writes.is_empty()
                && !computer.opens(&first)
        );
        // The next attempt waits, also behind a new look at the page.
        computer.screen.cancel();
        assert!(!computer.type_old(OLD) && !computer.opens(&first));
        assert!(
            computer
                .screen
                .view(0)
                .message
                .contains("Try again in 30 seconds")
        );
        // The lock itself does not count these attempts.
        computer.screen.cancel();
        computer.screen.lock();
        assert_eq!(computer.screen.view(0).message, "");
        if !present.is_empty() {
            computer.enter(present);
        }
        let later = lock::wait_ns(lock::FREE_ATTEMPTS);
        computer.screen.open(Task::Old, salt(), 2);
        OLD.chars().for_each(|letter| {
            computer
                .screen
                .press(Press::Char(letter), later, &mut computer.hands)
        });
        computer
            .screen
            .press(Press::Enter, later, &mut computer.hands);
        while computer.screen.has_work(later) {
            computer.screen.work(1, later, &mut computer.hands);
        }
        assert!(!computer.screen.is_shown() && computer.opens(&first));
    }
}

#[test]
fn a_guess_without_a_check_does_not_change_the_count() {
    let (files, _, _) = two_old_doors(NEW);
    let mut computer = Computer::start_and_unlock(&files, NEW);
    let mut closed = Computer::start(&computer.files()).hands.keys;
    for _ in 0..lock::FREE_ATTEMPTS {
        std::mem::swap(&mut computer.hands.keys, &mut closed);
        for _ in 0..3 {
            assert!(!computer.type_old("a"));
            assert!(
                computer
                    .screen
                    .view(0)
                    .message
                    .contains("present password first")
            );
        }
        std::mem::swap(&mut computer.hands.keys, &mut closed);
        assert!(!computer.type_old("a"));
    }
    assert!(!computer.type_old(OLD));
    assert!(
        computer
            .screen
            .view(0)
            .message
            .contains("Try again in 30 seconds")
    );
}

#[test]
fn a_power_cut_keeps_the_door_of_a_password_from_before() {
    for present in ["", NEW] {
        let (files, [first, second], _) = two_old_doors(present);
        let own = Computer::start_and_unlock(&files, present);
        let own = (!present.is_empty()).then(|| own.save(Kind::Programs));
        let act = |computer: &mut Computer| {
            if !present.is_empty() {
                computer.enter(present);
            }
            let is_back = computer.type_old(OLD);
            assert_eq!(
                is_back, !computer.hands.disk.off,
                "the person learns nothing of a failed write"
            );
        };
        let count = cut_everywhere(&files, act, |files, at| {
            let mut computer = Computer::start_and_unlock(files, present);
            assert!(
                own.iter().all(|copy| computer.opens(copy)),
                "{present} {at}"
            );
            assert!(
                computer.opens(&first) || computer.type_old(OLD),
                "{present} {at}"
            );
            assert!(computer.opens(&first), "{present} {at}");
            assert!(
                computer.type_old("second") && computer.opens(&second),
                "{present} {at}"
            );
        });
        assert_eq!(count, 3);
    }
}

#[test]
fn the_door_of_deleted_programs_goes_away() {
    for present in ["", NEW] {
        let (files, [first, second], _) = two_old_doors(present);
        let own = Computer::start_and_unlock(&files, present);
        let own = (!present.is_empty()).then(|| own.save(Kind::Programs));
        let act = |computer: &mut Computer| {
            if !present.is_empty() {
                computer.enter(present);
            }
            let writes = computer.hands.keys.forget_old(|_| false).unwrap();
            computer.hands.bring(writes);
        };
        cut_everywhere(&files, act, |files, at| {
            // After a cut the doors are there or not. The other programs go on.
            let mut computer = Computer::start_and_unlock(files, present);
            assert!(
                own.iter().all(|copy| computer.opens(copy)),
                "{present} {at}"
            );
            assert!(
                [Some(3), None].contains(
                    &computer
                        .hands
                        .keys
                        .forget_old(|_| false)
                        .map(|writes| writes.len())
                ),
                "{at}"
            );
        });
        // One program starts new. The password of the other one stays.
        let mut computer = Computer::start_and_unlock(&files, present);
        let writes = computer
            .hands
            .keys
            .forget_old(|key| *key == id(&second))
            .unwrap();
        computer.hands.bring(writes);
        assert!(
            !computer.hands.keys.is_behind_old(&id(&first))
                && computer.hands.keys.is_behind_old(&id(&second))
        );
        assert!(
            computer
                .hands
                .keys
                .forget_old(|key| *key == id(&second))
                .is_none(),
            "nothing changes"
        );
        assert!(computer.type_old("second") && computer.opens(&second) && !computer.opens(&first));
        let mut computer = Computer::start_and_unlock(&files, present);
        act(&mut computer);
        assert!(computer.hands.keys.forget_old(|_| false).is_none());
        for (password, copy) in [(OLD, &first), ("second", &second)] {
            assert!(!computer.type_old(password) && !computer.opens(copy));
            assert!(!computer.hands.keys.is_behind_old(&id(copy)));
            computer.screen.cancel();
            assert!(!thief_opens(&computer.files(), None, password, copy));
        }
    }
}

#[test]
fn a_password_from_before_waits_for_the_present_one() {
    let (files, [first, _], _) = two_old_doors(NEW);
    let mut computer = Computer::start_and_unlock(&files, NEW);
    assert!(computer.hands.keys.leave().is_none());
    assert!(!computer.type_old(OLD) && !computer.opens(&first));
    // The next kernel gets the present password one time.
    let mut computer = Computer::start_and_unlock(&computer.files(), NEW);
    assert!(computer.type_old(OLD) && computer.opens(&first));
    // A removal of the password takes its key away too.
    computer.change(NEW, "");
    assert!(computer.type_old("second"));
    let computer = Computer::start(&computer.files());
    assert!(computer.opens(&first));
}
