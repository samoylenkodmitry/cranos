use cranos_runtime::last_save::{
    ASK_AGAIN_NS, LIMIT_NS, LastSaves, Outcome, Refusal, Saved, Service,
};
use cranos_runtime::surface::Binding;

const EDITOR: Binding = Binding {
    instance: 1,
    surface: 2,
};
const GROUP: Binding = Binding {
    instance: 3,
    surface: 4,
};

#[derive(Default)]
struct Disk {
    asked: Vec<(String, u64)>,
    answers: Vec<Result<bool, i16>>,
    refusal: Option<Refusal>,
    left: usize,
    crash_ns: u64,
}

impl Service for Disk {
    type Ticket = usize;
    fn ask(&mut self, vol: &str, number: u64) -> Result<usize, Refusal> {
        if let Some(refusal) = self.refusal {
            return Err(refusal);
        }
        self.asked.push((vol.into(), number));
        Ok(self.asked.len() - 1)
    }
    fn answer(&mut self, ticket: usize) -> Option<Result<bool, i16>> {
        self.answers.get(ticket).copied()
    }
    fn leave(&mut self, _: usize) {
        self.left += 1;
    }
    fn lost_before(&mut self, _: &str) -> u64 {
        self.crash_ns
    }
}

fn short(saved: &[Saved]) -> Vec<(&str, &str, Outcome)> {
    saved
        .iter()
        .map(|s| (s.program.as_str(), s.vol.as_str(), s.outcome))
        .collect()
}

#[test]
fn a_program_is_saved_after_the_disk_has_its_files() {
    let (mut list, mut disk) = (LastSaves::new(), Disk::default());
    list.changed(EDITOR, "vol0", 5);
    list.changed(EDITOR, "vol0", 6);
    list.changed(GROUP, "vol1", 6);
    assert!(!list.is_busy() && list.poll(7, &mut disk).is_empty() && disk.asked.is_empty());

    list.guest_ended(EDITOR, &["Editor".into()], false, 10);
    assert!(list.is_busy() && list.is_saving("Editor") && list.programs() == ["Editor"]);
    assert!(list.poll(11, &mut disk).is_empty());
    assert_eq!(
        disk.asked,
        [(String::from("vol0"), 1)],
        "only the volume of this guest"
    );
    // The disk still works. The question keeps its number.
    disk.answers.push(Ok(false));
    assert!(
        list.poll(12, &mut disk).is_empty() && disk.asked.len() == 1 && list.is_saving("Editor")
    );
    assert!(
        list.poll(12 + ASK_AGAIN_NS, &mut disk).is_empty()
            && disk.asked[1] == (String::from("vol0"), 1)
    );
    disk.answers.push(Ok(true));
    let saved = list.poll(20 + ASK_AGAIN_NS, &mut disk);
    assert_eq!(short(&saved), [("Editor", "vol0", Outcome::Saved)]);
    assert_eq!(saved[0].took_ns, 10 + ASK_AGAIN_NS);
    assert!(!list.is_busy() && !list.is_saving("Editor"));

    // A program without a change costs nothing.
    list.guest_ended(EDITOR, &["Editor".into()], false, 30);
    assert!(!list.is_busy());
}

#[test]
fn one_sync_serves_the_ends_before_its_start() {
    let (mut list, mut disk) = (LastSaves::new(), Disk::default());
    for guest in [EDITOR, GROUP] {
        list.changed(guest, "vol0", 1);
    }
    list.program_ended(GROUP, "Mail", false, 2);
    list.guest_ended(EDITOR, &["Editor".into()], true, 3);
    assert!(list.poll(4, &mut disk).is_empty() && disk.asked.len() == 1);
    assert!(
        !list.is_saving("Editor") && list.is_saving("Mail"),
        "no person waits for a hidden program"
    );
    // The group writes on, and its next program ends while the disk works.
    list.changed(GROUP, "vol0", 5);
    list.program_ended(GROUP, "Chat", false, 6);
    assert!(list.poll(7, &mut disk).is_empty() && disk.asked.len() == 1);
    disk.answers.push(Ok(true));
    let saved = list.poll(8, &mut disk);
    assert_eq!(
        short(&saved),
        [
            ("Mail", "vol0", Outcome::Saved),
            ("Editor", "vol0", Outcome::Saved)
        ]
    );
    assert!(list.poll(9, &mut disk).is_empty() && disk.asked.len() == 2 && disk.asked[1].1 == 2);
    disk.answers.push(Ok(true));
    assert_eq!(
        short(&list.poll(10, &mut disk)),
        [("Chat", "vol0", Outcome::Saved)]
    );
    // The group changed nothing since the start of the last sync.
    list.guest_ended(GROUP, &["Office".into()], false, 11);
    assert!(!list.is_busy());

    // The last program of a group and its guest end together.
    list.changed(GROUP, "vol0", 12);
    list.program_ended(GROUP, "Mail", false, 13);
    list.guest_ended(GROUP, &["Office".into()], false, 14);
    assert_eq!(list.programs(), ["Mail"]);
    // A change after the end of the program belongs to the guest.
    list.changed(EDITOR, "vol0", 12);
    list.program_ended(EDITOR, "Notes", false, 13);
    list.changed(EDITOR, "vol0", 14);
    list.guest_ended(EDITOR, &["Work".into()], false, 15);
    assert_eq!(list.programs(), ["Mail", "Notes", "Work"]);
    // A crash of a shared guest ends its programs.
    list.changed(GROUP, "vol1", 15);
    list.guest_ended(GROUP, &["Chat".into(), "Mail".into()], false, 16);
    assert_eq!(list.programs(), ["Mail", "Notes", "Work", "Chat"]);
}

#[test]
fn an_error_of_the_disk_reaches_each_program_that_wrote() {
    let (mut list, mut disk) = (LastSaves::new(), Disk::default());
    list.changed(EDITOR, "vol0", 1);
    list.changed(GROUP, "vol0", 1);
    list.guest_ended(EDITOR, &["Editor".into()], false, 2);
    assert!(list.poll(3, &mut disk).is_empty());
    list.program_ended(GROUP, "Mail", false, 4);
    disk.answers.push(Err(-28));
    let refused = Outcome::Refused(-28);
    assert_eq!(
        short(&list.poll(5, &mut disk)),
        [("Editor", "vol0", refused), ("Mail", "vol0", refused)]
    );
    // Linux tells the error once. A new sync would say that all is well.
    list.changed(GROUP, "vol0", 6);
    list.guest_ended(GROUP, &["Office".into()], false, 7);
    assert_eq!(
        short(&list.poll(8, &mut disk)),
        [("Office", "vol0", refused)]
    );
    assert!(disk.asked.len() == 1 && !list.is_busy());
}

#[test]
fn no_end_waits_for_ever() {
    let (mut list, mut disk) = (LastSaves::new(), Disk::default());
    list.changed(EDITOR, "vol0", 1);
    list.guest_ended(EDITOR, &["Editor".into()], false, 2);
    // The service starts at the moment. It stops to answer after that.
    disk.refusal = Some(Refusal::Later);
    assert!(list.poll(3, &mut disk).is_empty() && list.is_saving("Editor"));
    disk.refusal = None;
    assert!(list.poll(3 + ASK_AGAIN_NS, &mut disk).is_empty() && disk.asked.len() == 1);
    assert!(list.poll(1 + LIMIT_NS, &mut disk).is_empty());
    assert_eq!(
        short(&list.poll(2 + LIMIT_NS, &mut disk)),
        [("Editor", "vol0", Outcome::Late)]
    );
    assert!(!list.is_busy() && disk.left == 1);

    for (refusal, outcome) in [
        (Refusal::Unmounted, Outcome::Saved),
        (Refusal::Unknown, Outcome::Unknown),
    ] {
        list.changed(EDITOR, "vol0", 1);
        list.guest_ended(EDITOR, &["Editor".into()], false, 2);
        disk.refusal = Some(refusal);
        assert_eq!(
            short(&list.poll(3, &mut disk)),
            [("Editor", "vol0", outcome)]
        );
    }
}

#[test]
fn a_crash_of_the_service_proves_nothing() {
    let (mut list, mut disk) = (LastSaves::new(), Disk::default());
    list.changed(EDITOR, "vol0", 1);
    list.changed(GROUP, "vol0", 1);
    list.guest_ended(EDITOR, &["Editor".into()], false, 2);
    assert!(list.poll(3, &mut disk).is_empty());
    // The new service has no change of the old one. Its sync succeeds at once.
    disk.crash_ns = 5;
    disk.answers.push(Ok(true));
    list.changed(GROUP, "vol0", 6);
    list.program_ended(GROUP, "Mail", false, 7);
    assert_eq!(
        short(&list.poll(8, &mut disk)),
        [("Editor", "vol0", Outcome::Crashed)]
    );
    assert!(list.poll(9, &mut disk).is_empty() && disk.asked.len() == 2 && disk.left == 1);
    disk.answers.push(Ok(true));
    assert_eq!(
        short(&list.poll(10, &mut disk)),
        [("Mail", "vol0", Outcome::Saved)]
    );
}
