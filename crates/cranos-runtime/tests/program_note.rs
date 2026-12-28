use cranos_runtime::program_note::{bytes, change, decode, encode, use_now};
use cranos_runtime::vm_snapshot::{
    MAX_SNAPSHOT_STORE_SLOTS, SnapshotStoreIndex, SnapshotStoreSlot, decode_store_index,
    encode_store_index,
};
use sha2::{Digest, Sha256};

const UNIT: u64 = SnapshotStoreIndex::SLOT_ALIGN;

fn slot(key: &str, position: u64, units: u64) -> SnapshotStoreSlot {
    SnapshotStoreSlot {
        app_key: key.into(),
        offset: position * UNIT,
        byte_len: units * UNIT,
        ..Default::default()
    }
}

fn keys(index: &SnapshotStoreIndex) -> Vec<&str> {
    index
        .slots
        .iter()
        .map(|slot| slot.app_key.as_str())
        .collect()
}

fn full() -> SnapshotStoreIndex {
    let mut index = SnapshotStoreIndex::default();
    index.add_copy(slot("closed", 1, 1), 11, false);
    index.add_copy(slot("new", 2, 1), 12, true);
    index.add_copy(slot("older", 3, 1), 13, true);
    index.add(slot("base:@linux", 4, 1));
    index.add_copy(slot("last", 5, 2), 15, true);
    use_now(&mut index.notes, "older");
    use_now(&mut index.notes, "last");
    index
}

#[test]
fn the_index_keeps_its_notes() {
    let mut index = full();
    change(&mut index.notes, "refused", |note| {
        (note.version, note.refused, note.settings, note.installed) = (9, 5, 77, true);
    });
    change(&mut index.notes, "last", |note| {
        note.set_holds_card(4, true)
    });
    let read = decode_store_index(&encode_store_index(&index).unwrap()).unwrap();
    assert_eq!(read.slots, index.slots);
    let sorted = |index: &SnapshotStoreIndex| {
        let mut notes = index.notes.clone();
        notes.sort_by(|a, b| a.key.cmp(&b.key));
        notes
    };
    assert_eq!(sorted(&read), sorted(&index));
}

#[test]
fn a_new_version_of_a_program_forgets_its_card() {
    let mut notes = Vec::new();
    change(&mut notes, "cards", |note| {
        (note.version, note.refused) = (3, 5);
        note.set_holds_card(3, true);
    });
    assert!(notes[0].needs_card_place(3) && notes[0].refuses(3, 5));
    assert!(!notes[0].needs_card_place(4));
    // The refusal belongs to the old version.
    notes[0].set_holds_card(4, true);
    assert!(notes[0].needs_card_place(4) && !notes[0].refuses(4, 5));
    notes[0].set_holds_card(4, false);
    assert!(!notes[0].needs_card_place(4));
}

#[test]
fn an_index_of_an_older_system_has_no_notes() {
    let index = SnapshotStoreIndex {
        slots: vec![slot("closed", 1, 1)],
        ..Default::default()
    };
    let read = decode_store_index(&encode_store_index(&index).unwrap()).unwrap();
    assert!(read.notes.is_empty());
    // The program belongs to the person. The start decides about its version.
    assert!(!read.is_prepared("closed"));
    assert!(read.has_version("closed", 5));
}

#[test]
fn a_full_index_drops_the_notes_without_a_use() {
    let name = |i: usize| format!("{i:0>100}");
    let mut index = SnapshotStoreIndex::default();
    const FULL: usize = 16;
    for i in 0..FULL {
        index.add_copy(slot(&name(i), 1 + i as u64, 1), 7, i % 4 == 0);
    }
    for i in 100..200 {
        change(&mut index.notes, &name(i), |note| note.refused = 5);
    }
    use_now(&mut index.notes, &name(150));
    let read = decode_store_index(&encode_store_index(&index).unwrap()).unwrap();
    assert_eq!(read.slots, index.slots);
    assert!(read.note(&name(150)).is_some());
    assert!(read.notes.len() < index.notes.len());
    // Without its note a prepared entry would look like one of the person.
    for i in (0..FULL).step_by(4) {
        assert!(read.is_prepared(&name(i)), "{i}");
    }
}

#[test]
fn a_full_index_of_an_older_system_keeps_its_entries_and_notes() {
    let mut index = SnapshotStoreIndex::default();
    index.add_copy(slot("program", 1, 1), 7, true);
    let mut page = encode_store_index(&SnapshotStoreIndex {
        notes: Vec::new(),
        ..index.clone()
    })
    .unwrap();
    let hash = page.len() - 32;
    // The head of the index and one entry.
    let at = 24 + 2 + "program".len() + 5 * 8 + 2 * 4 + 1;
    for missing in 0..4 {
        for used in [3, u32::MAX] {
            let mut notes = index.notes.clone();
            let room = hash - at - 5 - bytes("program".len()) - missing;
            let long = (0..room / bytes(100)).map(|i| format!("{i:0>100}"));
            for key in long.chain(["z".repeat(room % bytes(100) - bytes(0))]) {
                change(&mut notes, &key, |note| {
                    (note.version, note.used) = (9, used)
                });
            }
            let text = encode(&notes, hash - at);
            assert_eq!(text.len() + missing, hash - at);
            page[at..hash].fill(0);
            page[at..][..text.len()].copy_from_slice(&text);
            let digest = Sha256::digest(&page[..hash]);
            page[hash..].copy_from_slice(&digest);
            let read = decode_store_index(&page).unwrap();
            assert_eq!(read.slots, index.slots);
            assert_eq!(read.notes.len(), notes.len(), "{missing} {used}");
        }
    }
}

#[test]
fn the_index_has_places_for_many_programs() {
    let name = |i: u64| format!("a-program/with-a-name~{i:016x}");
    let check = |index: &SnapshotStoreIndex| {
        let page = encode_store_index(index).unwrap();
        let read = decode_store_index(&page).unwrap();
        assert_eq!(
            (&read.slots, &read.clean, read.wiping),
            (&index.slots, &index.clean, index.wiping)
        );
        // An older CranOS reads the first entries.
        assert_eq!(page[12] as usize, index.slots.len().min(16));
        for slot in &index.slots {
            assert_eq!(
                read.is_prepared(&slot.app_key),
                index.is_prepared(&slot.app_key),
                "{}",
                slot.app_key
            );
        }
    };
    // The switch "Keep programs after a close" is off for the programs with so many names.
    for marks in [0, 64] {
        let clean = (0..marks).map(|i| u64::MAX - i).collect();
        let mut index = SnapshotStoreIndex {
            clean,
            ..Default::default()
        };
        for i in 0..100 {
            let (offset, _) = index.make_room(1 << 40, UNIT, &name(i)).unwrap();
            index.add_copy(
                SnapshotStoreSlot {
                    offset,
                    ..slot(&name(i), 1, 1)
                },
                i,
                i % 2 == 0,
            );
            check(&index);
        }
        assert!(
            (20..=MAX_SNAPSHOT_STORE_SLOTS).contains(&index.slots.len()),
            "{}",
            index.slots.len()
        );
        // The person switches the memory of more programs off while the index is full.
        index.clean = (0..64).collect();
        index.wiping = true;
        check(&index);
    }
}

#[test]
fn broken_notes_give_an_empty_list() {
    let mut notes = Vec::new();
    use_now(&mut notes, "one");
    use_now(&mut notes, "two");
    let bytes = encode(&notes, 1000);
    assert_eq!(decode(&bytes).len(), 2);
    for len in 0..bytes.len() {
        assert!(decode(&bytes[..len]).is_empty(), "{len}");
    }
    assert!(encode(&notes, 10).is_empty());
}

#[test]
fn a_program_of_a_person_takes_the_places_of_prepared_ones_first() {
    let mut index = full();
    // Nobody ever used the first program.
    assert_eq!(
        index.make_room(7 * UNIT, UNIT, "mine"),
        Some((2 * UNIT, vec!["new".into()]))
    );
    assert_eq!(
        index.make_room(7 * UNIT, 2 * UNIT, "mine"),
        Some((2 * UNIT, vec!["older".into()]))
    );
    // `base:@linux` sits at `[4*UNIT, 5*UNIT)` and must never leave for a kept program.
    assert_eq!(index.make_room(7 * UNIT, 5 * UNIT, "mine"), None);
    // A 3-unit kept program evicts remaining prepared (`last`) then oldest kept (`closed`),
    // keeping `base:@linux` intact.
    let (at, gone) = index.make_room(7 * UNIT, 3 * UNIT, "mine").unwrap();
    assert_eq!(at, UNIT);
    assert_eq!(gone, ["last", "closed"]);
    assert_eq!(keys(&index), ["base:@linux"]);
    assert!(index.notes.iter().all(|note| !note.prepared));
}

#[test]
fn a_prepared_program_takes_only_the_place_of_an_older_prepared_one() {
    let mut index = full();
    let before = index.clone();
    // Nobody used it, so it takes no place. Free space is good for every program.
    assert_eq!(
        index.make_room_for_prepared(7 * UNIT, UNIT, "fresh", 16),
        None
    );
    assert_eq!(index, before);
    assert_eq!(
        index.make_room_for_prepared(8 * UNIT, UNIT, "fresh", 16),
        Some((7 * UNIT, vec![]))
    );
    use_now(&mut index.notes, "fresh");
    let place = index.make_room_for_prepared(7 * UNIT, 2 * UNIT, "fresh", 16);
    assert_eq!(place, Some((2 * UNIT, vec!["new".into(), "older".into()])));
    // The program of the person and the system stay. A try without success changes nothing.
    assert_eq!(
        index.make_room_for_prepared(7 * UNIT, 5 * UNIT, "fresh", 16),
        None
    );
    assert_eq!(keys(&index), ["closed", "base:@linux", "last"]);
    // The next version of a prepared program takes its own place.
    assert_eq!(
        index.make_room_for_prepared(7 * UNIT, 2 * UNIT, "last", 15),
        Some((2 * UNIT, vec![]))
    );
}

#[test]
fn a_prepared_program_never_replaces_the_copy_of_a_person() {
    let mut index = full();
    use_now(&mut index.notes, "closed");
    let before = index.clone();
    assert_eq!(
        index.make_room_for_prepared(100 * UNIT, UNIT, "closed", 11),
        None
    );
    assert_eq!(index, before);
    // No start can use a copy of another version of the program.
    let place = index
        .clone()
        .make_room_for_prepared(7 * UNIT, UNIT, "closed", 12);
    assert_eq!(place, Some((UNIT, vec![])));
    // A try without a place keeps the older prepared copy.
    assert_eq!(
        index.make_room_for_prepared(7 * UNIT, 6 * UNIT, "last", 15),
        None
    );
    assert_eq!(index, before);
}

#[test]
fn the_common_system_takes_prepared_then_kept_programs_and_respects_held() {
    let mut index = full();
    index.remove("base:@linux");
    assert_eq!(
        index.make_room(7 * UNIT, UNIT, "base:@linux"),
        Some((4 * UNIT, vec![]))
    );
    let place = index.make_room(7 * UNIT, 2 * UNIT, "base:@linux");
    assert_eq!(place, Some((2 * UNIT, vec!["new".into(), "older".into()])));
    // Unheld kept apps yield to the common Linux base container.
    let mut mine = SnapshotStoreIndex::default();
    mine.add_copy(slot("closed", 1, 6), 11, false);
    assert_eq!(
        mine.clone().make_room(7 * UNIT, UNIT, "base:@linux"),
        Some((UNIT, vec!["closed".into()]))
    );
    // Held slots (unreadable without key) stay protected.
    mine.held.push("closed".into());
    assert_eq!(mine.make_room(7 * UNIT, UNIT, "base:@linux"), None);
}

#[test]
fn a_copy_of_the_person_replaces_a_prepared_one() {
    let mut index = full();
    index.remove("new");
    index.add_copy(slot("new", 2, 1), 12, false);
    assert!(!index.is_prepared("new"));
    assert!(
        index.has_version("new", 12)
            && !index.has_version("new", 99)
            && !index.has_version("other", 12)
    );
    // A refusal belongs to one version. A copy of the next version ends it.
    change(&mut index.notes, "other", |note| {
        (note.version, note.refused) = (3, 5)
    });
    assert!(
        index.note("other").unwrap().refuses(3, 5) && !index.note("other").unwrap().refuses(4, 5)
    );
    index.add_copy(slot("other", 9, 1), 4, true);
    assert_eq!(index.note("other").unwrap().refused, 0);
}

#[test]
fn a_program_without_saved_memory_loses_its_prepared_copy() {
    use cranos_runtime::kept_memory::Rules;
    let rules = |keeps| Rules::new(vec![("last".into(), keeps)]);
    let mut index = full();
    assert_eq!(index.begin_wipe(&rules(false)), Some(vec!["last".into()]));
    index.wiping = false;
    assert!(!index.is_prepared("last") && !index.needs_wipe(&rules(false)));
    // The marks and the notes stand behind the entries.
    let stored = decode_store_index(&encode_store_index(&index).unwrap()).unwrap();
    assert_eq!(
        (&stored.clean, stored.notes.len()),
        (&index.clean, index.notes.len())
    );
    assert_eq!(stored.note("last"), index.note("last"));

    // The switch goes on, and a preparation begins. Its first chunks can lie on the disk without an entry.
    assert!(
        index
            .make_room_for_prepared(9 * UNIT, UNIT, "last", 15)
            .is_some()
    );
    assert!(!index.needs_wipe(&rules(true)));
    assert!(index.needs_wipe(&rules(false)));
}

const SYSTEM: &str = "base:@other";
const LINUX: &str = "base:@linux";

fn index_of(names: &[(&str, bool)]) -> SnapshotStoreIndex {
    let mut index = SnapshotStoreIndex::default();
    for (at, (name, prepared)) in names.iter().enumerate() {
        index.add_copy(
            slot(name, at as u64 + 1, 1),
            if *prepared { 7 } else { 0 },
            *prepared,
        );
    }
    index
}

#[test]
fn a_stored_system_evicts_prepared_then_kept_apps_and_never_leaves_for_a_kept_app() {
    let kept = [
        ("closed", false),
        (LINUX, false),
        ("fresh", true),
        ("later", true),
    ];
    let mut index = index_of(&kept);
    // Prepared programs leave first; `closed` stays when prepared space suffices.
    let (at, removed) = index
        .clone()
        .make_room_for_system(5 * UNIT, 2 * UNIT, SYSTEM, false)
        .unwrap();
    assert_eq!(
        (at, removed),
        (3 * UNIT, vec!["fresh".to_string(), "later".to_string()])
    );
    // Sibling `LINUX` at `[2*UNIT, 3*UNIT)` is never evicted for `SYSTEM`, so 3 contiguous units fail.
    let before = index.clone();
    assert_eq!(
        index.make_room_for_system(5 * UNIT, 3 * UNIT, SYSTEM, false),
        None
    );
    assert_eq!(index, before);

    let (at, removed) = index
        .make_room_for_system(8 * UNIT, 2 * UNIT, SYSTEM, false)
        .unwrap();
    assert_eq!((at, removed), (5 * UNIT, vec![]));
    index.add(SnapshotStoreSlot {
        byte_len: 2 * UNIT,
        offset: at,
        ..slot(SYSTEM, 0, 2)
    });
    // A prepared program never takes the place of a stored system or kept program.
    use_now(&mut index.notes, "last");
    assert_eq!(
        index
            .clone()
            .make_room_for_prepared(7 * UNIT, 3 * UNIT, "last", 1),
        None
    );
    // A kept program can take prepared space, but can never evict `LINUX` or `SYSTEM`.
    let (_, removed) = index.clone().make_room(7 * UNIT, 2 * UNIT, "mine").unwrap();
    assert_eq!(removed, ["fresh", "later"]);
    assert_eq!(index.clone().make_room(7 * UNIT, 4 * UNIT, "mine"), None);
    // Updating `LINUX` evicts prepared first, then oldest kept (`closed`), never sibling `SYSTEM`.
    let (_, removed) = index.clone().make_room(7 * UNIT, 3 * UNIT, LINUX).unwrap();
    assert_eq!(removed, ["fresh", "later"]);
    let (_, removed) = index.clone().make_room(7 * UNIT, 4 * UNIT, LINUX).unwrap();
    assert_eq!(removed, ["fresh", "later", "closed"]);
    assert_eq!(index.clone().make_room(7 * UNIT, 5 * UNIT, LINUX), None);
}

#[test]
fn a_copy_in_free_space_moves_no_other_copy() {
    let mut index = index_of(&[("closed", false), (SYSTEM, false), ("fresh", true)]);
    let before = index.clone();
    // Without free space the other way decides.
    for (key, system) in [("closed", false), (SYSTEM, true), ("mine", false)] {
        assert_eq!(index.free_place(5 * UNIT, 2 * UNIT, key, system), None);
        assert_eq!(index, before);
    }
    // The older system stays until the new one is complete.
    assert_eq!(
        index.free_place(5 * UNIT, UNIT, SYSTEM, true),
        Some(4 * UNIT)
    );
    assert_eq!(keys(&index), ["closed", SYSTEM, "fresh"]);
    index.add(slot(SYSTEM, 4, 1));
    assert_eq!(keys(&index), ["closed", "fresh", SYSTEM]);
    assert!(
        index.needs_wipe(&cranos_runtime::kept_memory::Rules::unknown().without_system(SYSTEM))
    );
    // The older copy of a program has another home. It leaves first.
    assert_eq!(
        index.free_place(5 * UNIT, 2 * UNIT, "closed", false),
        Some(UNIT)
    );
    assert_eq!(keys(&index), ["fresh", SYSTEM]);

    // The common Linux replaces the systems of an older CranOS, see `make_room`.
    let mut index = index_of(&[("base:old-image", false)]);
    assert_eq!(index.free_place(9 * UNIT, UNIT, LINUX, true), None);
}

#[test]
fn an_older_system_of_use_stays_until_the_new_one_is_complete() {
    let kept = [
        ("closed", false),
        (SYSTEM, false),
        ("fresh", true),
        ("later", true),
    ];
    let index = index_of(&kept);
    // The place of the older copy would be enough. It stays, and the prepared programs make place.
    let mut next = index.clone();
    let (at, removed) = next
        .make_room_for_system(5 * UNIT, 2 * UNIT, SYSTEM, true)
        .unwrap();
    assert_eq!(
        (at, removed),
        (3 * UNIT, vec!["fresh".to_string(), "later".to_string()])
    );
    assert_eq!(keys(&next), ["closed", SYSTEM]);
    // A power cut now leaves the older copy. The complete one takes its name.
    let stored = decode_store_index(&encode_store_index(&next).unwrap()).unwrap();
    assert_eq!(
        stored
            .slots
            .iter()
            .find(|slot| slot.app_key == SYSTEM)
            .map(|slot| slot.offset),
        Some(2 * UNIT)
    );
    next.add(SnapshotStoreSlot {
        byte_len: 2 * UNIT,
        offset: at,
        ..slot(SYSTEM, 0, 2)
    });
    assert_eq!(keys(&next), ["closed", SYSTEM]);
    assert_eq!(next.slots[1].offset, 3 * UNIT);
    // Without a place for both the older copy stays, and the index does not change.
    let mut next = index.clone();
    assert_eq!(
        next.make_room_for_system(5 * UNIT, 3 * UNIT, SYSTEM, true),
        None
    );
    assert_eq!(next, index);
    // Nobody can use the older copy, for example after a change of the disk of Windows. Then it leaves first.
    let (at, removed) = next
        .make_room_for_system(5 * UNIT, 3 * UNIT, SYSTEM, false)
        .unwrap();
    assert_eq!(
        (at, removed),
        (2 * UNIT, vec!["fresh".to_string(), "later".to_string()])
    );
    assert_eq!(keys(&next), ["closed"]);
}

#[test]
fn a_refused_system_leaves_the_disk() {
    let refused = cranos_runtime::kept_memory::Rules::unknown().without_system(SYSTEM);
    let mut index = index_of(&[("closed", false), (LINUX, false)]);
    // This disk never had the system, so the wipe has no reason.
    assert!(!index.needs_wipe(&refused));

    let (at, _) = index
        .make_room_for_system(8 * UNIT, UNIT, SYSTEM, false)
        .unwrap();
    // A save that ends early leaves blocks without an entry.
    assert!(
        index.needs_wipe(&refused)
            && !index.needs_wipe(&cranos_runtime::kept_memory::Rules::unknown())
    );
    index.add(slot(SYSTEM, at / UNIT, 1));
    index = decode_store_index(&encode_store_index(&index).unwrap()).unwrap();
    assert!(index.needs_wipe(&refused));
    assert_eq!(index.begin_wipe(&refused).unwrap(), [SYSTEM]);
    assert_eq!(keys(&index), ["closed", LINUX]);
    assert_eq!(index.begin_wipe(&refused), None);
    index = decode_store_index(&encode_store_index(&index).unwrap()).unwrap();
    assert!(index.needs_wipe(&refused), "a power cut ended the wipe");
    index.wiping = false;
    assert!(!index.needs_wipe(&refused));
}

#[test]
fn the_wipe_for_a_program_remembers_the_system() {
    let off = cranos_runtime::kept_memory::Rules::new(vec![("closed".into(), false)]);
    let mut index = index_of(&[("closed", false)]);
    let (at, _) = index
        .make_room_for_system(8 * UNIT, UNIT, SYSTEM, false)
        .unwrap();
    index.add(slot(SYSTEM, at / UNIT, 1));
    assert_eq!(index.begin_wipe(&off).unwrap(), ["closed"]);
    index.wiping = false;
    assert!(!index.needs_wipe(&off));
    // A newer copy can replace this entry. Its old blocks still wait for the wipe.
    assert!(index.remove(SYSTEM));
    assert!(index.needs_wipe(&off.without_system(SYSTEM)));
}
