use cranos_runtime::lock::{
    Derive, Disk, FREE_ATTEMPTS, File, Key, Press, Protection, Screen, Task, decode_attempts,
    encode, encode_attempts, protection, remote_allowed, rounds_for, wait_ns,
};

const SECOND: u64 = 1_000_000_000;

fn hash(password: &str, salt: &[u8], rounds: u32) -> [u8; 32] {
    Derive::new(password.as_bytes(), salt, rounds)
        .step(u32::MAX)
        .unwrap()
}

fn hex(bytes: &[u8]) -> String {
    bytes.iter().map(|byte| format!("{byte:02x}")).collect()
}

fn key(password: &str) -> Key {
    Key::new([7; 16], 10, hash(password, &[7; 16], 10))
}

#[test]
fn has_the_known_results() {
    // From RFC 7914, section 11, and from the published list for SHA-256 and the inputs of RFC 6070.
    assert_eq!(
        hex(&hash("passwd", b"salt", 1)),
        "55ac046e56e3089fec1691c22544b605f94185216dde0465e68b9d57c20dacbc"
    );
    assert_eq!(
        hex(&hash("password", b"salt", 4096)),
        "c5e478d59288c841aa530db6845c4c8d962893a001ce4e11a4963873aa98134a"
    );
}

#[test]
fn small_steps_give_the_same_result() {
    let mut steps = Derive::new(b"password", b"salt", 4096);
    let result = (0..).find_map(|_| steps.step(7)).unwrap();
    assert_eq!(result, hash("password", b"salt", 4096));
}

#[test]
fn a_long_password_is_not_cut() {
    let long = "x".repeat(100);
    assert_ne!(hash(&long, b"salt", 2), hash(&long[..64], b"salt", 2));
    // The key of a longer password is its hash. This is the rule of HMAC.
    assert_ne!(hash(&long, b"salt", 2), hash(&long[..99], b"salt", 2));
}

#[test]
fn the_file_keeps_the_password_without_showing_it() {
    let key = key("correct horse");
    let file = encode(Some(&key));
    assert!(!file.windows(5).any(|part| part == b"horse"));
    let Protection::Password(read) = protection(File::Content(&file), File::Missing) else {
        panic!("no password")
    };
    assert_eq!(read, key);
    assert!(read.accepts(&read.derive("correct horse").step(100).unwrap()));
    assert!(!read.accepts(&read.derive("correct horsE").step(100).unwrap()));
}

#[test]
fn a_damaged_file_uses_its_copy_and_never_opens() {
    let good = encode(Some(&key("a")));
    let mut bad = good.clone();
    bad[30] ^= 1;
    let locked = Protection::Password(key("a"));
    use File::{Content, Missing, Unreadable};
    assert_eq!(protection(Missing, Missing), Protection::Open);
    // The person removed the password. An old copy does not bring it back.
    assert_eq!(protection(Missing, Content(&good)), Protection::Open);
    assert_eq!(
        protection(Content(&encode(None)), Content(&good)),
        Protection::Open
    );
    assert_eq!(
        protection(Content(&encode(None)[..11]), Content(&good)),
        locked
    );
    assert_eq!(protection(Content(&good), Missing), locked);
    assert_eq!(protection(Content(&bad), Content(&good)), locked);
    assert_eq!(protection(Unreadable, Content(&good)), locked);
    assert_eq!(
        protection(Content(&bad), Content(&bad)),
        Protection::Damaged
    );
    assert_eq!(protection(Content(&bad), Missing), Protection::Damaged);
    assert_eq!(protection(Unreadable, Missing), Protection::Damaged);
    assert_eq!(protection(Content(&[]), Missing), Protection::Damaged);
    for end in 0..good.len() {
        assert_eq!(
            protection(Content(&good[..end]), Missing),
            Protection::Damaged
        );
    }
    // A cost of hours would lock the person out.
    let mut slow = good[..8].to_vec();
    slow.extend(u32::MAX.to_le_bytes());
    slow.extend(&good[12..60]);
    slow.extend(cranos_runtime::block_volume::crc32_ieee(&slow).to_le_bytes());
    assert_eq!(protection(Content(&slow), Missing), Protection::Damaged);
}

#[test]
fn waits_longer_after_each_wrong_attempt() {
    assert_eq!(wait_ns(FREE_ATTEMPTS - 1), 0);
    let waits: Vec<u64> = (FREE_ATTEMPTS..FREE_ATTEMPTS + 7)
        .map(|count| wait_ns(count) / SECOND)
        .collect();
    assert_eq!(waits, [30, 60, 120, 240, 480, 900, 900]);
    assert_eq!(wait_ns(u32::MAX) / SECOND, 900);
}

#[derive(Default)]
struct Files {
    attempts: u32,
    key: Option<Option<Key>>,
    full: bool,
    counts_nothing: bool,
}

impl Disk for Files {
    fn write_attempts(&mut self, count: u32) -> Result<(), String> {
        if self.counts_nothing {
            return Err("write error".into());
        }
        self.attempts = count;
        Ok(())
    }

    fn write_key(&mut self, key: Option<&Key>) -> Result<(), String> {
        if self.full {
            return Err("full".into());
        }
        self.key = Some(key.cloned());
        Ok(())
    }
}

fn type_in(screen: &mut Screen, text: &str, now: u64, disk: &mut Files) {
    text.chars()
        .for_each(|letter| screen.press(Press::Char(letter), now, disk));
    screen.press(Press::Enter, now, disk);
}

fn enter(screen: &mut Screen, text: &str, now: u64, disk: &mut Files) {
    type_in(screen, text, now, disk);
    while screen.is_busy() {
        screen.work(3, now, disk);
    }
}

fn locked(attempts: u32) -> Screen {
    Screen::at_start(Protection::Password(key("open sesame")), attempts, 0)
}

#[test]
fn only_the_password_opens_the_desktop() {
    let (mut screen, mut disk) = (locked(0), Files::default());
    assert!(screen.is_locked() && screen.is_shown());
    enter(&mut screen, "sesame", 0, &mut disk);
    assert!(screen.is_locked());
    assert_eq!(
        (
            screen.view(0).message.as_str(),
            screen.view(0).letters,
            disk.attempts
        ),
        ("Wrong password.", 0, 1)
    );
    // No key leaves the screen without the password.
    screen.press(Press::Escape, 0, &mut disk);
    screen.press(Press::Enter, 0, &mut disk);
    screen.cancel();
    screen.open(Task::Remove, [0; 16], 1);
    assert!(screen.is_locked() && !screen.view(0).cancel);
    "opem"
        .chars()
        .for_each(|letter| screen.press(Press::Char(letter), 0, &mut disk));
    screen.press(Press::Backspace, 0, &mut disk);
    enter(&mut screen, "n sesame", 0, &mut disk);
    assert!(!screen.is_shown() && !screen.is_locked());
    assert_eq!(disk.attempts, 0);
    assert!(screen.lock() && screen.is_locked());
}

#[test]
fn the_number_of_an_attempt_is_on_the_disk_before_its_check() {
    let (mut screen, mut disk) = (locked(0), Files::default());
    type_in(&mut screen, "open sesame", 0, &mut disk);
    assert!(screen.is_busy() && screen.is_locked() && screen.view(0).busy);
    assert_eq!(disk.attempts, 1);
}

#[test]
fn a_restart_gives_no_new_attempt() {
    let (mut screen, mut disk) = (locked(0), Files::default());
    for _ in 0..FREE_ATTEMPTS {
        enter(&mut screen, "a", 0, &mut disk);
    }
    assert_eq!(disk.attempts, FREE_ATTEMPTS);
    enter(&mut screen, "open sesame", 29 * SECOND, &mut disk);
    assert!(screen.is_locked() && disk.attempts == FREE_ATTEMPTS);
    assert_eq!(
        screen.view(28 * SECOND).message,
        "Wrong password. Try again in 2 seconds."
    );
    // The power goes. The clock starts at zero and the wait too.
    let mut screen = locked(disk.attempts);
    enter(&mut screen, "open sesame", 29 * SECOND, &mut disk);
    assert!(screen.is_locked());
    // The typed letters stay during the wait.
    enter(&mut screen, "", 30 * SECOND, &mut disk);
    assert!(!screen.is_shown() && disk.attempts == 0);
}

fn ends(screen: &mut Screen, now: u64, disk: &mut Files) -> bool {
    while screen.has_work(now) {
        screen.work(3, now, disk);
    }
    !screen.is_busy()
}

const UNSAVED: &str = "CranOS cannot save the number of attempts. Each attempt takes 30 seconds.";

#[test]
fn an_attempt_without_a_saved_number_waits_before_its_check() {
    let (mut screen, mut disk) = (
        locked(0),
        Files {
            counts_nothing: true,
            ..Files::default()
        },
    );
    // The right password waits like a wrong one, so the time says nothing about it.
    for (at, password) in [(0, "guess"), (40 * SECOND, "open sesame")] {
        type_in(&mut screen, password, at, &mut disk);
        assert_eq!(
            (screen.view(at).message.as_str(), screen.view(at).busy),
            (UNSAVED, true)
        );
        assert!(!ends(&mut screen, at + 30 * SECOND - 1, &mut disk) && screen.is_locked());
        // More keys start no second check.
        type_in(&mut screen, "open sesame", at + SECOND, &mut disk);
        screen.press(Press::Escape, at + SECOND, &mut disk);
        assert!(!ends(&mut screen, at + 30 * SECOND - 1, &mut disk) && screen.is_locked());
        assert!(ends(&mut screen, at + 30 * SECOND, &mut disk));
        assert_eq!(screen.is_locked(), password == "guess");
    }
    // A new start gives no fast attempt.
    let mut screen = locked(disk.attempts);
    type_in(&mut screen, "open sesame", SECOND, &mut disk);
    assert!(!ends(&mut screen, 31 * SECOND - 1, &mut disk) && screen.is_locked());
    assert!(ends(&mut screen, 31 * SECOND, &mut disk) && !screen.is_locked());
}

#[test]
fn a_write_that_fails_after_30_seconds_adds_no_second_wait() {
    let (mut screen, mut disk) = (
        locked(0),
        Files {
            counts_nothing: true,
            ..Files::default()
        },
    );
    type_in(&mut screen, "open sesame", 0, &mut disk);
    // The write returned its error at this time.
    assert!(ends(&mut screen, 30 * SECOND, &mut disk) && !screen.is_locked());
}

#[test]
fn unsaved_attempts_count_in_memory_and_reach_a_disk_that_works_again() {
    let (mut screen, mut disk) = (
        locked(0),
        Files {
            counts_nothing: true,
            ..Files::default()
        },
    );
    for turn in 0..u64::from(FREE_ATTEMPTS) {
        type_in(&mut screen, "guess", turn * 30 * SECOND, &mut disk);
        assert!(ends(&mut screen, (turn + 1) * 30 * SECOND, &mut disk) && screen.is_locked());
    }
    let now = u64::from(FREE_ATTEMPTS) * 30 * SECOND;
    // The usual wait after five wrong attempts comes on top.
    assert_eq!(
        screen.view(now).message,
        "Wrong password. Try again in 30 seconds."
    );
    disk.counts_nothing = false;
    enter(&mut screen, "guess", now + 30 * SECOND, &mut disk);
    assert_eq!(disk.attempts, FREE_ATTEMPTS + 1);
    let mut screen = locked(disk.attempts);
    assert_eq!(screen.view(0).message, "Try again in 60 seconds.");
    type_in(&mut screen, "open sesame", 60 * SECOND, &mut disk);
    assert!(ends(&mut screen, 60 * SECOND, &mut disk) && !screen.is_locked());
    assert_eq!(disk.attempts, 0);
}

#[test]
fn a_cancelled_change_forgets_the_wait() {
    let (mut screen, mut disk) = (locked(0), Files::default());
    enter(&mut screen, "open sesame", 0, &mut disk);
    disk.counts_nothing = true;
    screen.open(Task::Change, [9; 16], 10);
    type_in(&mut screen, "open sesame", 0, &mut disk);
    screen.press(Press::Escape, SECOND, &mut disk);
    assert!(!screen.is_shown() && !screen.is_busy());
    // The new password needs no saved number.
    screen.open(Task::Change, [9; 16], 10);
    type_in(&mut screen, "open sesame", SECOND, &mut disk);
    assert!(ends(&mut screen, 31 * SECOND, &mut disk));
    for _ in 0..3 {
        type_in(&mut screen, "new", 31 * SECOND, &mut disk);
        assert!(ends(&mut screen, 31 * SECOND, &mut disk));
    }
    assert!(!screen.is_shown() && matches!(disk.key, Some(Some(_))));
}

#[test]
fn sets_a_password_after_two_equal_entries_and_one_check() {
    let (mut screen, mut disk) = (Screen::new(), Files::default());
    assert!(!screen.lock() && !screen.is_shown());
    screen.open(Task::Set, [9; 16], 10);
    assert!(screen.is_shown() && !screen.is_locked());
    enter(&mut screen, "new", 0, &mut disk);
    enter(&mut screen, "mew", 0, &mut disk);
    assert_eq!(
        screen.view(0).message,
        "The two passwords are different. Start again."
    );
    enter(&mut screen, "new", 0, &mut disk);
    enter(&mut screen, "new", 0, &mut disk);
    assert!(disk.key.is_none() && screen.is_shown());
    enter(&mut screen, "old", 0, &mut disk);
    assert!(disk.key.is_none() && screen.is_shown());
    enter(&mut screen, "new", 0, &mut disk);
    assert!(!screen.is_shown() && screen.has_password());
    let saved = disk.key.take().unwrap();
    let file = encode(saved.as_ref());
    let mut screen = Screen::at_start(
        protection(File::Content(&file), File::Missing),
        disk.attempts,
        0,
    );
    enter(&mut screen, "new", 0, &mut disk);
    assert!(!screen.is_shown());
}

#[test]
fn a_cancel_or_a_full_disk_changes_nothing() {
    let (mut screen, mut disk) = (locked(0), Files::default());
    enter(&mut screen, "open sesame", 0, &mut disk);
    screen.open(Task::Change, [9; 16], 10);
    enter(&mut screen, "wrong", 0, &mut disk);
    assert_eq!(
        (screen.view(0).title, disk.attempts),
        ("Enter the present password", 1)
    );
    enter(&mut screen, "open sesame", 0, &mut disk);
    enter(&mut screen, "new", 0, &mut disk);
    enter(&mut screen, "new", 0, &mut disk);
    disk.full = true;
    enter(&mut screen, "new", 0, &mut disk);
    assert_eq!(screen.view(0).title, "Choose a password");
    // The first Escape clears the field. The second one goes back.
    screen.press(Press::Char('x'), 0, &mut disk);
    screen.press(Press::Escape, 0, &mut disk);
    assert!(screen.is_shown());
    screen.press(Press::Escape, 0, &mut disk);
    assert!(!screen.is_shown() && disk.key.is_none());
    assert!(screen.lock());
    enter(&mut screen, "open sesame", 0, &mut disk);
    assert!(!screen.is_locked());
}

#[test]
fn the_present_password_removes_the_password() {
    let (mut screen, mut disk) = (locked(0), Files::default());
    enter(&mut screen, "open sesame", 0, &mut disk);
    screen.open(Task::Remove, [9; 16], 10);
    enter(&mut screen, "open sesame", 0, &mut disk);
    assert_eq!(disk.key, Some(None));
    assert!(!screen.is_shown() && !screen.has_password() && !screen.lock());
}

#[test]
fn a_lock_during_a_change_forgets_the_change() {
    let (mut screen, mut disk) = (locked(0), Files::default());
    enter(&mut screen, "open sesame", 0, &mut disk);
    screen.open(Task::Change, [9; 16], 10);
    enter(&mut screen, "open sesame", 0, &mut disk);
    enter(&mut screen, "new", 0, &mut disk);
    assert!(screen.lock());
    enter(&mut screen, "new", 0, &mut disk);
    assert!(screen.is_locked() && disk.key.is_none());
}

#[test]
fn a_damaged_password_names_the_way_out() {
    let (mut screen, mut disk) = (
        Screen::at_start(Protection::Damaged, 0, 0),
        Files::default(),
    );
    enter(&mut screen, "anything", 0, &mut disk);
    let view = screen.view(0);
    assert!(
        screen.is_locked() && view.field.is_none() && view.message.contains("EFI/cranos/LOCK.KEY")
    );
}

#[test]
fn warns_about_letters_outside_of_the_us_keyboard() {
    let (mut screen, mut disk) = (Screen::new(), Files::default());
    screen.open(Task::Set, [9; 16], 10);
    enter(&mut screen, "gr\u{fc}n", 0, &mut disk);
    enter(&mut screen, "gr\u{fc}n", 0, &mut disk);
    assert!(screen.view(0).message.contains("US keyboard"));
}

#[test]
fn a_check_takes_a_third_of_a_second() {
    assert_eq!(rounds_for(10_000, 2_000_000), 1_500_000);
    assert_eq!(rounds_for(10_000, 1_000_000_000), 600_000);
    assert_eq!(rounds_for(10_000, 0), 50_000_000);
}

#[test]
fn a_damaged_count_gives_no_advantage() {
    let mut file = encode_attempts(3);
    assert_eq!(decode_attempts(File::Content(&file)), 3);
    file[8] = 0;
    assert!(wait_ns(decode_attempts(File::Content(&file))) > 0);
    assert!(wait_ns(decode_attempts(File::Unreadable)) > 0);
    assert_eq!(decode_attempts(File::Missing), 0);
}

#[test]
fn a_locked_computer_answers_only_callers_with_its_token() {
    assert!(remote_allowed("GET", "/health", false) && remote_allowed("GET", "/reboot", false));
    for (method, path) in [
        ("POST", "/reboot"),
        ("GET", "/screen.bmp"),
        ("POST", "/input"),
        ("GET", "/new"),
    ] {
        assert!(!remote_allowed(method, path, false), "{path}");
        assert!(remote_allowed(method, path, true));
    }
}
