//! Sticks come and go while other sticks stay open.
use cranos_runtime::stick::{Found, Volume};
use cranos_runtime::sticks::{End, OPEN, StartDisk, Step, Sticks, is_stick};
use cranos_runtime::storage_service::FsKind;

fn volume(label: &str) -> Volume {
    Volume { part: 1, start: 1 << 20, len: 1 << 30, fs: FsKind::Exfat, id: vec![1, 2, 3, 4], label: label.into() }
}

/// The stick `first` has another first sector than all others.
fn found(first: u8, volumes: Vec<Volume>) -> Found {
    Found { volumes, first: vec![first; 512], ..Found::default() }
}

/// Plugs in a stick while CranOS runs.
fn add(sticks: &mut Sticks, number: usize, volumes: Vec<Volume>) {
    sticks.add(number, 1 << 30, found(number as u8, volumes), false);
}

fn titles(sticks: &Sticks) -> Vec<(String, String)> {
    sticks.rows().into_iter().map(|row| (row.vol, row.title)).collect()
}

fn pairs(rows: &[(&str, &str)]) -> Vec<(String, String)> {
    rows.iter().map(|(vol, title)| (vol.to_string(), title.to_string())).collect()
}

#[test]
fn a_row_has_the_name_that_a_person_knows() {
    let mut sticks = Sticks::new();
    let sized = |label: &str, len| Volume { len, ..volume(label) };
    add(&mut sticks, 0, vec![volume("PHOTOS")]);
    // A stick with the text "16 GB" on it has a little less.
    add(&mut sticks, 1, vec![sized("", 15_502_147_584)]);
    add(&mut sticks, 2, vec![sized("  ", 64 << 20)]);
    let before = [("usb1", "PHOTOS"), ("usb2", "USB Stick 16 GB"), ("usb3", "USB Stick 67 MB")];
    assert_eq!(titles(&sticks), pairs(&before));
    // Two sticks with one name differ. A name stays the same when another stick comes or goes.
    add(&mut sticks, 3, vec![volume("PHOTOS"), volume("DATA"), volume("PHOTOS")]);
    let both = [("usb4", "PHOTOS (2)"), ("usb5", "DATA"), ("usb6", "PHOTOS (3)")];
    assert_eq!(titles(&sticks), pairs(&[&before[..], &both].concat()));
    sticks.keep(|number| number == 3);
    assert_eq!(titles(&sticks), pairs(&both));
    add(&mut sticks, 4, vec![volume("PHOTOS")]);
    assert_eq!(titles(&sticks).last(), pairs(&[("usb7", "PHOTOS")]).last());
}

#[test]
fn a_text_names_the_stick() {
    let mut sticks = Sticks::new();
    add(&mut sticks, 0, vec![volume("PHOTOS")]);
    add(&mut sticks, 1, vec![volume("A"), volume("B"), volume("C")]);
    assert_eq!(sticks.find("usb3").unwrap().title(), "A, B and C");
}

#[test]
fn a_name_never_comes_back() {
    let mut sticks = Sticks::new();
    add(&mut sticks, 0, vec![volume("")]);
    assert_eq!(sticks.open("usb1"), Ok(Step::Start { place: 0, number: 0, changes: false }));
    assert_eq!(sticks.unwanted().count(), 0);
    assert_eq!(sticks.keep(|_| false).iter().map(|gone| (gone.number, gone.loss.clone())).collect::<Vec<_>>(), [(0, None)]);
    assert!(sticks.unwanted().eq([0]) && !sticks.is_empty());
    // The same stick in the same port is another disk for CranOS.
    add(&mut sticks, 1, vec![volume("")]);
    assert!(sticks.open("usb1").is_err() && sticks.place("usb1").is_err());
    // The guest of the first stick still ends, so the second stick gets another place.
    assert_eq!(sticks.open("usb2"), Ok(Step::Start { place: 1, number: 1, changes: false }));
    assert_eq!(sticks.ended(0, End::Ran), None, "a pull is no fault of the guest");
    assert_eq!(sticks.unwanted().count(), 0, "the second stick is still there");
    assert_eq!(sticks.open("usb2"), Ok(Step::Wait { place: 1 }));
}

#[test]
fn the_volumes_of_a_stick_share_a_guest() {
    let mut sticks = Sticks::new();
    add(&mut sticks, 7, vec![volume("ONE"), volume("TWO")]);
    assert_eq!(sticks.open("usb2"), Ok(Step::Start { place: 0, number: 7, changes: false }));
    assert_eq!(sticks.open("usb1"), Ok(Step::Wait { place: 0 }));
    assert_eq!((sticks.place("usb1"), sticks.place("usb2")), (Ok(0), Ok(0)));
    // An eject of one volume closes the stick.
    assert_eq!(sticks.eject("usb1"), Ok(Some(0)));
    assert!(sticks.eject("usb2").is_err() && sticks.open("usb2").is_err());
    assert_eq!(sticks.ended(0, End::Ran), None);
    assert!(sticks.rows().is_empty());
    assert!(sticks.open("usb1").unwrap_err().contains("plug it in again"));
}

#[test]
fn the_fifth_stick_waits() {
    let mut sticks = Sticks::new();
    for number in 0..=OPEN {
        add(&mut sticks, number, vec![volume("")]);
    }
    for number in 0..OPEN {
        let vol = format!("usb{}", number + 1);
        assert_eq!(sticks.open(&vol), Ok(Step::Start { place: number, number, changes: false }));
    }
    let last = format!("usb{}", OPEN + 1);
    assert!(sticks.open(&last).unwrap_err().contains("Eject one"));
    // The place is free after the end of the guest, not after the click.
    assert_eq!(sticks.eject("usb2"), Ok(Some(1)));
    assert!(sticks.open(&last).is_err());
    sticks.ended(1, End::Ran);
    assert_eq!(sticks.open(&last), Ok(Step::Start { place: 1, number: OPEN, changes: false }));
}

#[test]
fn a_guest_that_ends_by_itself_gets_one_more_try() {
    let mut sticks = Sticks::new();
    add(&mut sticks, 0, vec![volume("PHOTOS")]);
    sticks.open("usb1").unwrap();
    let first = sticks.ended(0, End::Ran).expect("a text");
    assert!(first.contains("PHOTOS") && first.contains("once more"), "{first}");
    assert_eq!(sticks.place("usb1"), Err(first));
    assert_eq!(sticks.open("usb1"), Ok(Step::Start { place: 0, number: 0, changes: false }));
    let second = sticks.ended(0, End::Ran).expect("a text");
    assert!(second.contains("plug it in again"), "{second}");
    assert!(sticks.open("usb1").is_err());
    // The row stays, because the stick is still in the computer.
    assert_eq!(sticks.rows().len(), 1);
    sticks.keep(|_| false);
    add(&mut sticks, 1, vec![volume("PHOTOS")]);
    assert!(sticks.open("usb2").is_ok());
}

#[test]
fn a_guest_without_a_place_to_run_is_no_crash() {
    let mut sticks = Sticks::new();
    add(&mut sticks, 0, vec![volume("")]);
    for _ in 0..3 {
        assert!(matches!(sticks.open("usb1"), Ok(Step::Start { .. })));
        assert_eq!(sticks.ended(0, End::NotStarted("no memory".into())), None);
        assert_eq!(sticks.place("usb1"), Err("no memory".into()));
    }
}

#[test]
fn a_stick_that_no_guest_can_read_is_closed_with_the_reason() {
    let mut sticks = Sticks::new();
    add(&mut sticks, 0, vec![volume("")]);
    for _ in 0..3 {
        assert!(matches!(sticks.open("usb1"), Ok(Step::Start { .. })));
        sticks.close(0, "no answer");
        assert!(sticks.unwanted().eq([0]));
        assert_eq!(sticks.place("usb1"), Err("no answer".into()));
        // The guest still runs, so nobody starts another one for the same stick.
        assert!(sticks.open("usb1").is_err());
        assert_eq!(sticks.ended(0, End::Ran), None, "CranOS ended it");
        assert_eq!(sticks.place("usb1"), Err("no answer".into()));
    }
}

#[test]
fn only_a_number_makes_the_name_of_a_volume() {
    assert!(is_stick("usb1") && is_stick("usb12"));
    assert!(!["usb", "usb1a", "vol1", "exfat0", ""].iter().any(|vol| is_stick(vol)));
}

#[test]
fn an_eject_that_fails_leaves_the_stick_open() {
    let mut sticks = Sticks::new();
    add(&mut sticks, 0, vec![volume("")]);
    sticks.open("usb1").unwrap();
    assert_eq!(sticks.eject("usb1"), Ok(Some(0)));
    sticks.keep_open(0);
    assert_eq!(sticks.open("usb1"), Ok(Step::Wait { place: 0 }));
    // Without a guest nothing has to be saved.
    add(&mut sticks, 1, vec![volume("")]);
    assert_eq!(sticks.eject("usb2"), Ok(None));
    assert_eq!(titles(&sticks), pairs(&[("usb1", "USB Stick 1 GB")]));
}

const PULLED: &str = "was pulled out before its eject. The last changes can be missing on it.";

#[test]
fn the_first_change_opens_the_stick_again() {
    let mut sticks = Sticks::new();
    sticks.set_start(StartDisk::Inside);
    add(&mut sticks, 0, vec![volume("PHOTOS")]);
    assert_eq!(sticks.open("usb1"), Ok(Step::Start { place: 0, number: 0, changes: false }));
    assert_eq!(sticks.open_for_changes("usb1"), Ok(Step::End { place: 0 }));
    // Everybody waits for the end of the guest that only reads. The stick keeps its row.
    assert_eq!((sticks.open("usb1"), sticks.open_for_changes("usb1")), (Ok(Step::Later), Ok(Step::Later)));
    assert!(sticks.place("usb1").is_err() && sticks.eject("usb1").is_err());
    assert!(!sticks.rows()[0].ends);
    assert_eq!(sticks.ended(0, End::Ran), None);
    assert_eq!(sticks.open_for_changes("usb1"), Ok(Step::Start { place: 0, number: 0, changes: true }));
    assert_eq!((sticks.open("usb1"), sticks.open_for_changes("usb1")), (Ok(Step::Wait { place: 0 }), Ok(Step::Wait { place: 0 })));
    let gone = sticks.keep(|_| false);
    assert_eq!(gone[0].loss, Some(format!("PHOTOS {PULLED}")));
}

#[test]
fn a_reader_opens_a_stick_for_reading_after_a_fault() {
    let mut sticks = Sticks::new();
    sticks.set_start(StartDisk::Inside);
    add(&mut sticks, 0, vec![volume("PHOTOS")]);
    assert_eq!(sticks.open_for_changes("usb1"), Ok(Step::Start { place: 0, number: 0, changes: true }));
    let why = sticks.ended(0, End::Ran).unwrap();
    assert!(why.contains("can be missing"), "{why}");
    assert_eq!(sticks.open("usb1"), Ok(Step::Start { place: 0, number: 0, changes: false }));
    // Nothing is missing after an eject.
    assert_eq!(sticks.eject("usb1"), Ok(Some(0)));
    sticks.ended(0, End::Ran);
    assert_eq!(sticks.keep(|_| false)[0].loss, None);
}

#[test]
fn some_sticks_stay_closed_for_changes() {
    let guid = [9; 16];
    let mut sticks = Sticks::new();
    let mut closed = |vol: &str, sticks: &mut Sticks, word: &str| {
        let why = sticks.closed(vol).expect(word);
        assert!(why.contains(word) && why.contains("PHOTOS"), "{why}");
        assert_eq!(sticks.open_for_changes(vol), Err(why));
        assert!(matches!(sticks.open(vol), Ok(Step::Start { place: 0, changes: false, .. })), "a person can read it");
        sticks.ended(0, End::NotStarted(String::new()));
    };
    sticks.set_start(StartDisk::Guid(guid));
    sticks.add(0, 1 << 30, Found { guids: vec![[1; 16], guid], ..found(0, vec![volume("PHOTOS")]) }, true);
    closed("usb1", &mut sticks, "CranOS started from the stick");
    sticks.add(1, 1 << 30, Found { linux_sleeps: true, ..found(1, vec![volume("PHOTOS")]) }, false);
    closed("usb2", &mut sticks, "Linux is asleep on");
    add(&mut sticks, 2, vec![volume("PHOTOS")]);
    assert!(sticks.closed("usb3").is_none() && sticks.wants_protection("usb3"));
    sticks.set_protected("usb3", true);
    closed("usb3", &mut sticks, "Look for a switch");
    add(&mut sticks, 3, vec![Volume { fs: FsKind::Ntfs, ..volume("PHOTOS") }]);
    closed("usb4", &mut sticks, "cannot change files on PHOTOS (4) yet");
    sticks.allow("usb3").unwrap();
    assert!(sticks.is_allowed("usb3") && !sticks.is_allowed("usb2") && sticks.allow("usb9").is_err());
}

#[test]
fn each_stick_from_the_start_can_be_the_start_disk() {
    let guid = [9; 16];
    let at_start = |start, others: bool| {
        let mut sticks = Sticks::new();
        sticks.set_start(start);
        sticks.add(0, 1 << 30, found(0, vec![volume("")]), true);
        if others {
            sticks.add(1, 1 << 30, Found { guids: vec![guid], ..found(1, vec![volume("")]) }, true);
        }
        sticks
    };
    let closed = |sticks: &Sticks, vol: &str| sticks.closed(vol).is_some();
    assert!(!closed(&at_start(StartDisk::Inside, false), "usb1"));
    assert!(closed(&at_start(StartDisk::Unknown, true), "usb1") && closed(&at_start(StartDisk::Unknown, true), "usb2"));
    // The stick with the identifier is the start disk, so the other one is free.
    assert!(!closed(&at_start(StartDisk::Guid(guid), true), "usb1") && closed(&at_start(StartDisk::Guid(guid), true), "usb2"));
    let mut sticks = at_start(StartDisk::Guid(guid), false);
    assert!(closed(&sticks, "usb1"), "no disk has the identifier");
    // The person pulls the stick out and plugs it in again. A stick from later is another one.
    sticks.keep(|_| false);
    sticks.add(2, 1 << 30, found(0, vec![volume("")]), false);
    sticks.add(3, 1 << 30, found(3, vec![volume("")]), false);
    sticks.add(4, 1 << 31, found(0, vec![volume("")]), false);
    assert!(closed(&sticks, "usb2") && !closed(&sticks, "usb3") && !closed(&sticks, "usb4"));
}

#[test]
fn the_end_of_the_session_saves_each_stick_in_use() {
    let mut sticks = Sticks::new();
    sticks.set_start(StartDisk::Inside);
    for (number, label) in ["READ", "WRITTEN", "CRASHED", "NEVER"].iter().enumerate() {
        add(&mut sticks, number, vec![volume(label)]);
        sticks.set_protected(&format!("usb{}", number + 1), false);
    }
    sticks.open("usb1").unwrap();
    sticks.open_for_changes("usb2").unwrap();
    sticks.open_for_changes("usb3").unwrap();
    sticks.ended(2, End::Ran);
    let used = sticks.in_use(|number| number == 1 || number == 2);
    let used: Vec<_> = used.iter().map(|stick| (stick.vol.as_str(), stick.title.as_str(), stick.changes)).collect();
    // A guest that ended by itself can leave changes in the memory of its stick.
    assert_eq!(used, [("usb1", "READ", false), ("usb2", "WRITTEN", true), ("usb3", "CRASHED", true)]);

    // The person cancels the restart after the sticks have saved.
    assert_eq!(sticks.eject("usb2"), Ok(Some(1)));
    assert!(sticks.is_ending("usb2") && !sticks.is_ejected("usb2"));
    sticks.ended(1, End::Ran);
    assert!(!sticks.is_ending("usb2") && sticks.is_ejected("usb2"));
    assert!(sticks.open("usb2").is_err());
    sticks.use_again(1);
    assert_eq!(sticks.open("usb2"), Ok(Step::Start { place: 1, number: 1, changes: false }));
}
