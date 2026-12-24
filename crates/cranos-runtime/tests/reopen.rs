use cranos_runtime::reopen::*;
use cranos_runtime::system_config::{BootApp, BuiltinBootApp};

const S: u64 = 1_000_000_000;

fn item(name: &str, memory: Memory) -> Item {
    let app = BootApp::Container(format!("desktop/{name}"));
    Item { app, label: name.into(), temporary: false, memory, places: Vec::new() }
}

fn place(title: &str, x: f32) -> Place {
    Place { title: title.into(), x, y: 40.0, w: 640.0, h: 480.0, ..Place::default() }
}

fn now(seconds: u64, store: Store) -> Now {
    Now { ns: seconds * S, store, runs: false, settled: true }
}

#[test]
fn the_list_comes_back_as_it_was() {
    let mut editor = item("editor", Memory::Copy(7));
    editor.temporary = true;
    editor.places = vec![
        place("a, b = c", -20.0),
        Place { maximized: true, minimized: true, workspace: 1, common: true, ..place("", 3.0) },
    ];
    let files = Item { app: BootApp::Builtin(BuiltinBootApp::Files), ..item("Files", Memory::Usual) };
    let list = vec![files, editor, item("calc", Memory::New)];
    let notes = vec!["Notes starts new next time.".to_string(), "a = b".into()];
    assert_eq!(decode(&encode(&list, &notes)), Some((list, notes.clone())));
    assert_eq!(decode(&encode(&[], &notes)), Some((vec![], notes)));
    assert_eq!(decode(&encode(&[], &[])), Some((vec![], vec![])));

    let mut wild = item("calc", Memory::New);
    wild.label = "Calc\nprogram=builtin:files".into();
    let (read, notes) = decode(&encode(&[wild], &["a\nprogram=builtin:files".into()])).unwrap();
    assert_eq!((read.len(), notes.len()), (1, 1), "a text cannot add a program: {read:?}");
}

#[test]
fn a_damaged_list_opens_nothing() {
    let file = encode(&[item("editor", Memory::Copy(7))], &[]);
    for len in 0..file.len() {
        assert_eq!(decode(&file[..len]), None, "{len} bytes");
    }
    for at in 0..file.len() {
        let mut file = file.clone();
        file[at] ^= 1;
        assert_eq!(decode(&file), None, "byte {at}");
    }
    assert_eq!(decode(b"CRNOPEN 2\nend=00000000\n"), None);
}

#[test]
fn programs_open_one_after_the_other() {
    let mut queue = Queue::new();
    let (first, second) = (item("first", Memory::Usual), item("second", Memory::New));
    queue.add(first.clone());
    queue.add(second.clone());
    queue.add(Item { memory: Memory::New, ..first.clone() });
    let mut state = now(1, Store::Missing);
    assert_eq!(queue.poll(state), Some(Step::Open(first)));
    state.settled = false;
    assert_eq!(queue.poll(state), None);
    state.ns += TURN_NS;
    assert_eq!(queue.poll(state), Some(Step::Open(second)), "a slow program holds the others for a short time");
    assert!(queue.is_empty(), "a program opens once");
}

#[test]
fn a_copy_works_only_when_nobody_used_the_program() {
    for (store, step) in [
        (Store::Open(Some(7)), Step::Open as fn(Item) -> Step),
        (Store::Open(Some(8)), Step::Leave),
        (Store::Open(None), Step::Leave),
        (Store::Missing, Step::Ask),
    ] {
        let mut queue = Queue::new();
        queue.add(item("editor", Memory::Copy(7)));
        assert_eq!(queue.poll(now(1, Store::Opens)), None, "the disk can still come");
        assert_eq!(queue.poll(now(2, store)), Some(step(item("editor", Memory::Copy(7)))), "{store:?}");
        assert!(queue.is_empty());
    }
}

#[test]
fn a_disk_that_does_not_open_becomes_a_question() {
    let mut queue = Queue::new();
    queue.add(item("editor", Memory::Copy(7)));
    let mut state = now(1, Store::Opens);
    assert_eq!(queue.poll(state), None);
    state.ns += DISK_NS;
    assert_eq!(queue.poll(state), Some(Step::Ask(item("editor", Memory::Copy(7)))));
}

#[test]
fn a_program_that_still_ends_comes_back_after_its_end() {
    let mut queue = Queue::new();
    queue.add(item("editor", Memory::Usual));
    queue.add(item("calc", Memory::Usual));
    let mut state = now(1, Store::Open(None));
    state.runs = true;
    assert_eq!(queue.poll(state), None);
    state.ns += 10 * S;
    assert_eq!(queue.poll(state), None);
    state.runs = false;
    assert_eq!(queue.poll(state), Some(Step::Open(item("editor", Memory::Usual))));
    state.runs = true;
    assert_eq!(queue.poll(state), None);
    state.ns += END_NS;
    assert_eq!(queue.poll(state), Some(Step::Leave(item("calc", Memory::Usual))), "it runs on");
}

#[test]
fn a_program_without_a_network_lets_the_others_go_first() {
    let mut queue = Queue::new();
    queue.add(item("browser", Memory::Usual));
    queue.add(item("calc", Memory::Usual));
    let state = now(1, Store::Open(None));
    let Some(Step::Open(browser)) = queue.poll(state) else { panic!() };
    queue.later(browser);
    assert_eq!(queue.poll(state), Some(Step::Open(item("calc", Memory::Usual))));
    assert_eq!(queue.next(), Some(&item("browser", Memory::Usual)));
}

#[test]
fn each_window_gets_its_own_place_once() {
    let mut places = Places::new();
    places.expect("Editor", vec![place("one", 1.0), place("two", 2.0), place("three", 3.0)], 0);
    assert_eq!(places.take("Other", "one", true, S), None);
    assert_eq!(places.take("Editor", "two", true, S).unwrap().x, 2.0);
    assert_eq!(places.take("Editor", "Welcome", false, S), None, "a picture at the start");
    assert_eq!(places.take("Editor", "new title", true, S).unwrap().x, 1.0);
    assert!(!places.is_empty(S));
    assert_eq!(places.take("Editor", "three", false, S).unwrap().x, 3.0);
    assert!(places.is_empty(S), "nobody looks for windows any more");
    assert_eq!(places.take("Editor", "three", true, S), None);

    places.expect("Editor", vec![place("one", 1.0)], 0);
    assert!(!places.is_empty(PLACE_NS - 1));
    assert!(places.is_empty(PLACE_NS), "a program without a window");
    assert_eq!(places.take("Editor", "one", true, PLACE_NS), None, "too late");
}

#[test]
fn a_place_fits_into_a_smaller_display() {
    let place = Place { w: 1900.0, ..place("one", 1200.0) }.into_area((1280.0, 700.0));
    assert_eq!((place.x, place.y, place.w, place.h), (0.0, 40.0, 1280.0, 480.0));
}

/// An editor that keeps its memory and a player that must start new.
fn plan() -> Plan {
    let open = |guest, name: &str, before| {
        Open { guest: Some(guest), key: name.into(), item: item(name, Memory::New), before, saves: false }
    };
    let files = Item { app: BootApp::Builtin(BuiltinBootApp::Files), ..item("Files", Memory::Usual) };
    let desk = Open { guest: None, key: String::new(), item: files, before: None, saves: false };
    let mut plan = Plan::new(vec![desk, open(1, "editor", Some(3)), open(2, "player", None)]);
    assert!(plan.has(1) && plan.has(2) && !plan.has(3));
    plan.ends(1, true);
    assert_eq!(plan.keys(), ["editor"]);
    plan
}

fn memories(gate: Gate) -> Vec<Memory> {
    let Gate::Write(items) = gate else { panic!("{gate:?}") };
    items.into_iter().map(|item| item.memory).collect()
}

#[test]
fn the_list_names_each_copy() {
    let mut plan = plan();
    assert_eq!(memories(plan.gate(|_| Some(9))), [Memory::Usual, Memory::Copy(9), Memory::New]);
    assert!(!plan.has_written());
    // The desktop goes on while the disk writes.
    plan.writes(Some(3));
    assert_eq!(plan.gate(|_| Some(9)), Gate::Writing(3));
    assert!(plan.has_written());
    plan.written(true);
    assert_eq!(plan.gate(|_| Some(9)), Gate::Open);
    assert!(plan.has_written());
}

#[test]
fn an_older_copy_is_no_copy_of_this_end() {
    let mut plan = plan();
    for copy in [None, Some(3)] {
        assert_eq!(plan.gate(|_| copy), Gate::Lost(vec!["editor".into()]), "{copy:?}");
    }
    plan.go_without();
    assert_eq!(memories(plan.gate(|_| Some(3))), [Memory::Usual, Memory::New, Memory::New]);
}

#[test]
fn a_program_that_ends_by_force_starts_new() {
    let mut plan = plan();
    plan.ends(1, false);
    assert_eq!(memories(plan.gate(|_| Some(9))), [Memory::Usual, Memory::New, Memory::New]);
}

#[test]
fn a_list_without_a_disk_waits_for_the_person() {
    let mut plan = plan();
    plan.writes(None);
    assert_eq!(plan.gate(|_| Some(9)), Gate::Unlisted);
    assert!(plan.has_written(), "the disk can have a part of it");
    plan.go_without();
    assert_eq!(plan.gate(|_| Some(9)), Gate::Open);
}

#[test]
fn a_cancelled_end_brings_back_what_closed_without_a_question() {
    let back: Vec<Item> = plan().back().collect();
    assert_eq!(back, [item("editor", Memory::Usual)]);
}

#[test]
fn the_question_names_the_programs_that_must_save_first() {
    let told = |programs: &[(&str, Fate)]| {
        promise(&programs.iter().map(|(name, fate)| (name.to_string(), *fate)).collect::<Vec<_>>())
    };
    assert_eq!(told(&[("A", Fate::Returns)]), ["Open programs come back at the next start."]);
    assert_eq!(
        told(&[("A", Fate::New), ("B", Fate::Returns), ("C", Fate::Ends)])[1..],
        [
            "A cannot keep its memory. It asks you to save first and starts new.",
            "C asks you to save first. It does not come back.",
        ]
    );
    assert_eq!(
        told(&[("A", Fate::New), ("B", Fate::New), ("C", Fate::New)])[1..],
        ["A, B and C cannot keep their memory. They ask you to save first and start new."]
    );
}

#[test]
fn the_settings_file_keeps_the_choice() {
    use cranos_runtime::system_config::SystemConfig;
    let usual = SystemConfig::default().encode().unwrap();
    let mut cfg = SystemConfig::default();
    cfg.set_reopen(false);
    let file = cfg.encode().unwrap();
    assert!(String::from_utf8_lossy(&file[12..]).contains("restart.reopen=off\n"));
    assert_eq!(SystemConfig::decode(&file).unwrap(), cfg);
    cfg.set_reopen(true);
    assert_eq!(cfg.encode().unwrap(), usual);
}

mod store {
    use cranos_runtime::vm_snapshot::*;

    const MIB: u64 = 1 << 20;

    fn slot(key: &str, offset: u64) -> SnapshotStoreSlot {
        SnapshotStoreSlot {
            app_key: key.into(),
            offset: offset * MIB,
            byte_len: 30 * MIB,
            image_size: 1,
            home_write_seq: 0,
            generation: 0,
            mem_mib: 64,
            chunk_count: 1,
            vcpu_count: 1,
        }
    }

    fn keys(index: &SnapshotStoreIndex) -> Vec<&str> {
        let mut keys: Vec<&str> = index.slots.iter().map(|slot| slot.app_key.as_str()).collect();
        keys.sort();
        keys
    }

    #[test]
    fn a_copy_never_gets_the_number_of_a_removed_one() {
        let mut index = SnapshotStoreIndex::default();
        let mut last = 0;
        for _ in 0..5 {
            index.slots.clear();
            index.seq += 1;
            index.add(slot("editor", 4));
            index.seq += 1;
            assert!(index.slots[0].generation > last, "{last}");
            last = index.slots[0].generation;
        }
    }

    #[test]
    fn the_copies_of_one_shutdown_do_not_remove_each_other() {
        let mut index = SnapshotStoreIndex::default();
        index.add(slot("editor", 4));
        index.add(slot("old", 40));
        let before = index.clone();
        let stays = |key: &str| key == "editor";
        // The place of the old copy is not enough, so also this one stays.
        assert_eq!(index.make_room_beside(80 * MIB, 60 * MIB, "player", stays), None);
        assert_eq!(keys(&index), keys(&before));
        let (_, removed) = index.make_room_beside(80 * MIB, 30 * MIB, "player", stays).unwrap();
        assert_eq!(removed, ["old"]);
        assert_eq!(keys(&index), ["editor"]);
    }

    #[test]
    fn a_copy_with_another_layout_of_the_guest_does_not_fit() {
        let image = SnapshotImage { size: 4096, superblock_sha256: [7; 32] };
        let here = image.with_layout(1, [2, 3]);
        assert_eq!(here, image.with_layout(1, [2, 3]));
        assert_ne!(here, image, "a copy from before the numbers");
        assert_ne!(here, image.with_layout(2, [2, 3]));
        assert_ne!(here, image.with_layout(1, [2, 4]), "another processor");
        assert_eq!(SnapshotImage::default().with_layout(1, [2, 3]), SnapshotImage::default());
    }
}
