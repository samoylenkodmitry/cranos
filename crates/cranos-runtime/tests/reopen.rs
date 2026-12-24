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
        Place { maximized: true, minimized: true, ..place("", 3.0) },
    ];
    let files = Item { app: BootApp::Builtin(BuiltinBootApp::Files), ..item("Files", Memory::Usual) };
    let list = vec![files, editor, item("calc", Memory::New)];
    assert_eq!(decode(&encode(&list)), Some(list));
    assert_eq!(decode(&encode(&[])), Some(vec![]));

    let mut wild = item("calc", Memory::New);
    wild.label = "Calc\nprogram=builtin:files".into();
    let read = decode(&encode(&[wild])).unwrap();
    assert_eq!(read.len(), 1, "a name cannot add a program: {read:?}");
}

#[test]
fn a_damaged_list_opens_nothing() {
    let file = encode(&[item("editor", Memory::Copy(7))]);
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
    assert_eq!(places.take("Editor", "three", false, S).unwrap().x, 3.0);
    assert_eq!(places.take("Editor", "three", true, S), None);

    places.expect("Editor", vec![place("one", 1.0)], 0);
    assert_eq!(places.take("Editor", "one", true, PLACE_NS), None, "too late");
}

#[test]
fn a_place_fits_into_a_smaller_display() {
    let place = Place { w: 1900.0, ..place("one", 1200.0) }.into_area((1280.0, 700.0));
    assert_eq!((place.x, place.y, place.w, place.h), (0.0, 40.0, 1280.0, 480.0));
}
