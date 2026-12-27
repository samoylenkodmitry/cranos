use cranos_runtime::stick::Volume;
use cranos_runtime::sticks::{End, OPEN, Step, Sticks, is_stick};
use cranos_runtime::storage_service::FsKind;

fn volume(label: &str) -> Volume {
    Volume {
        part: 1,
        start: 1 << 20,
        len: 1 << 30,
        fs: FsKind::Exfat,
        id: vec![1, 2, 3, 4],
        label: label.into(),
    }
}

fn titles(sticks: &Sticks) -> Vec<(String, String)> {
    sticks
        .rows()
        .into_iter()
        .map(|row| (row.vol, row.title))
        .collect()
}

fn pairs(rows: &[(&str, &str)]) -> Vec<(String, String)> {
    rows.iter()
        .map(|(vol, title)| (vol.to_string(), title.to_string()))
        .collect()
}

#[test]
fn a_row_has_the_name_that_a_person_knows() {
    let mut sticks = Sticks::new();
    let sized = |label: &str, len| Volume {
        len,
        ..volume(label)
    };
    sticks.add(0, vec![volume("PHOTOS")]);
    // A stick with the text "16 GB" on it has a little less.
    sticks.add(1, vec![sized("", 15_502_147_584)]);
    sticks.add(2, vec![sized("  ", 64 << 20)]);
    let before = [
        ("usb1", "PHOTOS"),
        ("usb2", "USB Stick 16 GB"),
        ("usb3", "USB Stick 67 MB"),
    ];
    assert_eq!(titles(&sticks), pairs(&before));
    // Two sticks with one name differ. A name stays the same when another stick comes or goes.
    sticks.add(3, vec![volume("PHOTOS"), volume("DATA"), volume("PHOTOS")]);
    let both = [
        ("usb4", "PHOTOS (2)"),
        ("usb5", "DATA"),
        ("usb6", "PHOTOS (3)"),
    ];
    assert_eq!(titles(&sticks), pairs(&[&before[..], &both].concat()));
    sticks.keep(|number| number == 3);
    assert_eq!(titles(&sticks), pairs(&both));
    sticks.add(4, vec![volume("PHOTOS")]);
    assert_eq!(titles(&sticks).last(), pairs(&[("usb7", "PHOTOS")]).last());
}

#[test]
fn a_text_names_the_stick() {
    let mut sticks = Sticks::new();
    sticks.add(0, vec![volume("PHOTOS")]);
    sticks.add(1, vec![volume("A"), volume("B"), volume("C")]);
    let text = sticks.find("usb1").unwrap().read_only("usb1").unwrap();
    assert_eq!(
        text,
        "CranOS cannot change files on PHOTOS yet. You can copy files from it."
    );
    assert_eq!(sticks.find("usb3").unwrap().title(), "A, B and C");
}

#[test]
fn a_name_never_comes_back() {
    let mut sticks = Sticks::new();
    sticks.add(0, vec![volume("")]);
    assert_eq!(
        sticks.open("usb1"),
        Ok(Step::Start {
            place: 0,
            number: 0
        })
    );
    assert_eq!(sticks.unwanted().count(), 0);
    assert_eq!(sticks.keep(|_| false), [0]);
    assert!(sticks.unwanted().eq([0]) && !sticks.is_empty());
    // The same stick in the same port is another disk for CranOS.
    sticks.add(1, vec![volume("")]);
    assert!(sticks.open("usb1").is_err() && sticks.place("usb1").is_err());
    // The guest of the first stick still ends, so the second stick gets another place.
    assert_eq!(
        sticks.open("usb2"),
        Ok(Step::Start {
            place: 1,
            number: 1
        })
    );
    assert_eq!(
        sticks.ended(0, End::Ran),
        None,
        "a pull is no fault of the guest"
    );
    assert_eq!(
        sticks.unwanted().count(),
        0,
        "the second stick is still there"
    );
    assert_eq!(sticks.open("usb2"), Ok(Step::Wait { place: 1 }));
}

#[test]
fn the_volumes_of_a_stick_share_a_guest() {
    let mut sticks = Sticks::new();
    sticks.add(7, vec![volume("ONE"), volume("TWO")]);
    assert_eq!(
        sticks.open("usb2"),
        Ok(Step::Start {
            place: 0,
            number: 7
        })
    );
    assert_eq!(sticks.open("usb1"), Ok(Step::Wait { place: 0 }));
    assert_eq!((sticks.place("usb1"), sticks.place("usb2")), (Ok(0), Ok(0)));
    // An eject of one volume closes the stick.
    assert_eq!(sticks.eject("usb1"), Ok(Some(0)));
    assert!(sticks.eject("usb2").is_err() && sticks.open("usb2").is_err());
    assert_eq!(sticks.ended(0, End::Ran), None);
    assert!(sticks.rows().is_empty());
    assert!(
        sticks
            .open("usb1")
            .unwrap_err()
            .contains("plug it in again")
    );
}

#[test]
fn the_fifth_stick_waits() {
    let mut sticks = Sticks::new();
    for number in 0..=OPEN {
        sticks.add(number, vec![volume("")]);
    }
    for number in 0..OPEN {
        let vol = format!("usb{}", number + 1);
        assert_eq!(
            sticks.open(&vol),
            Ok(Step::Start {
                place: number,
                number
            })
        );
    }
    let last = format!("usb{}", OPEN + 1);
    assert!(sticks.open(&last).unwrap_err().contains("Eject one"));
    // The place is free after the end of the guest, not after the click.
    assert_eq!(sticks.eject("usb2"), Ok(Some(1)));
    assert!(sticks.open(&last).is_err());
    sticks.ended(1, End::Ran);
    assert_eq!(
        sticks.open(&last),
        Ok(Step::Start {
            place: 1,
            number: OPEN
        })
    );
}

#[test]
fn a_guest_that_ends_by_itself_gets_one_more_try() {
    let mut sticks = Sticks::new();
    sticks.add(0, vec![volume("PHOTOS")]);
    sticks.open("usb1").unwrap();
    let first = sticks.ended(0, End::Ran).expect("a text");
    assert!(
        first.contains("PHOTOS") && first.contains("once more"),
        "{first}"
    );
    assert_eq!(sticks.place("usb1"), Err(first));
    assert_eq!(
        sticks.open("usb1"),
        Ok(Step::Start {
            place: 0,
            number: 0
        })
    );
    let second = sticks.ended(0, End::Ran).expect("a text");
    assert!(second.contains("plug it in again"), "{second}");
    assert!(sticks.open("usb1").is_err());
    // The row stays, because the stick is still in the computer.
    assert_eq!(sticks.rows().len(), 1);
    sticks.keep(|_| false);
    sticks.add(1, vec![volume("PHOTOS")]);
    assert!(sticks.open("usb2").is_ok());
}

#[test]
fn a_guest_without_a_place_to_run_is_no_crash() {
    let mut sticks = Sticks::new();
    sticks.add(0, vec![volume("")]);
    for _ in 0..3 {
        assert!(matches!(sticks.open("usb1"), Ok(Step::Start { .. })));
        assert_eq!(sticks.ended(0, End::NotStarted("no memory".into())), None);
        assert_eq!(sticks.place("usb1"), Err("no memory".into()));
    }
}

#[test]
fn a_stick_that_no_guest_can_read_is_closed_with_the_reason() {
    let mut sticks = Sticks::new();
    sticks.add(0, vec![volume("")]);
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
    assert!(
        !["usb", "usb1a", "vol1", "exfat0", ""]
            .iter()
            .any(|vol| is_stick(vol))
    );
}

#[test]
fn an_eject_that_fails_leaves_the_stick_open() {
    let mut sticks = Sticks::new();
    sticks.add(0, vec![volume("")]);
    sticks.open("usb1").unwrap();
    assert_eq!(sticks.eject("usb1"), Ok(Some(0)));
    sticks.keep_open(0);
    assert_eq!(sticks.open("usb1"), Ok(Step::Wait { place: 0 }));
    // Without a guest nothing has to be saved.
    sticks.add(1, vec![volume("")]);
    assert_eq!(sticks.eject("usb2"), Ok(None));
    assert_eq!(titles(&sticks), pairs(&[("usb1", "USB Stick 1 GB")]));
}
