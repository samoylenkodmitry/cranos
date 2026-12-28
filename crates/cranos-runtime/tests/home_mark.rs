use cranos_runtime::home_mark::*;
use cranos_runtime::storage_rpc::{RpcTicket, VfsMessage};
use cranos_runtime::surface::Binding;
use cranos_runtime::vfs_bridge::{
    STATUS_EAGAIN, STATUS_EIO, STATUS_ENOENT, STATUS_ENOSYS, STATUS_ESTALE, STATUS_OK,
};
use cranos_runtime::vm_snapshot::{SnapshotImage, SnapshotManifest, app_slot};

const EDITOR: Binding = Binding {
    instance: 7,
    surface: 70,
};
const MAIL: Binding = Binding {
    instance: 8,
    surface: 80,
};
const TICKET: RpcTicket = RpcTicket(5);
const CLOSE: Save = Save {
    surface: 70,
    exit_after: true,
};

fn folder(path: &str) -> Folder {
    Folder {
        vol: "vol0".into(),
        path: path.into(),
    }
}

fn homes() -> Homes {
    let mut homes = Homes::new();
    homes.open(EDITOR, folder("/vol0/homes/editor"), true);
    homes.open(MAIL, folder("/vol0/homes/mail"), false);
    homes
}

fn closed(answer: Option<i16>, now_ns: u64) -> (Homes, Vec<Watched>) {
    let mut homes = homes();
    let Watch::Send(watch) = homes.watch(CLOSE, 42) else {
        panic!()
    };
    assert_eq!(
        (watch.step, watch.number, watch.origin),
        (STEP_WATCH, 42, origin(EDITOR))
    );
    assert_eq!(watch.folder.path, "/vol0/homes/editor");
    homes.sent(CLOSE, 42, TICKET, 0);
    let ends = homes.poll(
        now_ns,
        |ticket| if ticket == TICKET { answer } else { None },
    );
    (homes, ends)
}

fn watched(save: Save) -> Watched {
    Watched {
        save,
        status: Some(STATUS_OK),
        left: None,
    }
}

#[test]
fn the_program_saves_its_memory_after_the_watch() {
    let (mut homes, ends) = closed(None, WATCH_NS - 1);
    assert!(ends.is_empty() && homes.is_waiting());
    assert_eq!(homes.poll(WATCH_NS - 1, |_| Some(0)), [watched(CLOSE)]);
    assert!(!homes.is_waiting() && homes.poll(WATCH_NS, |_| Some(0)).is_empty());

    let Some(Kept::Valid(keep)) = homes.keep(70) else {
        panic!()
    };
    assert_eq!((keep.step, keep.number, keep.origin), (STEP_KEEP, 42, 0));
    assert_eq!(homes.close(EDITOR), None);
    assert_eq!(homes.watch(CLOSE, 43), Watch::Ready);
}

#[test]
fn a_checkpoint_uses_its_number_once() {
    let mut homes = homes();
    let checkpoint = Save {
        exit_after: false,
        ..CLOSE
    };
    assert!(matches!(homes.watch(checkpoint, 42), Watch::Send(_)));
    homes.sent(checkpoint, 42, TICKET, 0);
    assert_eq!(homes.poll(1, |_| Some(0)), [watched(checkpoint)]);
    assert!(matches!(homes.keep(70), Some(Kept::Valid(_))));
    assert_eq!(homes.keep(70), Some(Kept::Worthless));
    assert!(matches!(homes.watch(CLOSE, 43), Watch::Send(request) if request.number == 43));
}

#[test]
fn a_second_click_changes_nothing() {
    let mut homes = homes();
    let checkpoint = Save {
        exit_after: false,
        ..CLOSE
    };
    assert!(matches!(homes.watch(checkpoint, 42), Watch::Send(_)));
    homes.sent(checkpoint, 42, TICKET, 0);
    // The person closes the window while the watch for a checkpoint is on its way.
    assert_eq!(homes.watch(CLOSE, 43), Watch::Wait);
    assert_eq!(homes.watch(checkpoint, 44), Watch::Wait);
    assert_eq!(homes.poll(1, |_| Some(0)), [watched(CLOSE)]);
    assert_eq!(homes.watch(CLOSE, 45), Watch::Ready);
    assert!(matches!(homes.keep(70), Some(Kept::Valid(keep)) if keep.number == 42));
}

#[test]
fn a_program_without_a_watch_cannot_keep_its_memory() {
    let answers = [
        (None, WATCH_NS),
        (Some(STATUS_EIO), 1),
        (Some(STATUS_ENOSYS), 1),
        (Some(-95), 1),
    ];
    for (answer, now) in answers {
        let (mut homes, ends) = closed(answer, now);
        let left = answer.is_none().then_some(TICKET);
        assert_eq!(
            ends,
            [Watched {
                save: CLOSE,
                status: answer,
                left
            }]
        );
        assert!(!ends[0].ok());
        assert!(!homes.can_watch(70) && homes.can_watch(80) && homes.can_watch(90));
        assert_eq!(homes.keep(70), Some(Kept::Worthless));
        // The person clicks again, and now the service answers.
        assert!(matches!(homes.watch(CLOSE, 43), Watch::Send(request) if request.number == 43));
        homes.sent(CLOSE, 43, TICKET, 0);
        assert_eq!(homes.poll(1, |_| Some(0)), [watched(CLOSE)]);
        assert!(homes.can_watch(70));
    }
    // The watch never left.
    let mut homes = homes();
    assert!(matches!(homes.watch(CLOSE, 42), Watch::Send(_)) && homes.can_watch(70));
    homes.refused(70);
    assert!(!homes.can_watch(70));
    assert_eq!(
        (homes.keep(70), homes.close(EDITOR)),
        (Some(Kept::Worthless), None)
    );
}

#[test]
fn a_watch_without_a_copy_is_forgotten() {
    let (mut homes, _) = closed(Some(0), 1);
    let (forget, ticket) = homes.close(EDITOR).unwrap();
    assert_eq!(
        (forget.step, forget.number, forget.origin, ticket),
        (STEP_FORGET, 42, 0, None)
    );
    // The program ended before the answer. The service can have the watch.
    let (mut homes, _) = closed(None, 1);
    let (forget, ticket) = homes.close(EDITOR).unwrap();
    assert_eq!((forget.step, ticket), (STEP_FORGET, Some(TICKET)));
    assert!(!homes.is_waiting() && homes.close(MAIL).is_none() && homes.close(MAIL).is_none());
}

#[test]
fn a_program_without_a_folder_needs_no_watch() {
    let mut homes = homes();
    assert_eq!(
        homes.watch(
            Save {
                surface: 90,
                exit_after: true
            },
            1
        ),
        Watch::Ready
    );
    assert_eq!(homes.keep(90), None);
}

#[test]
fn a_restart_ends_the_marks_of_some_volumes() {
    let homes = homes();
    assert!(
        homes.lasts(70) && !homes.lasts(80) && homes.lasts(90),
        "90 has no home folder"
    );
}

#[test]
fn a_guest_is_never_the_desktop() {
    assert_eq!(
        origin(Binding {
            instance: 0,
            surface: 1
        }),
        0
    );
    for instance in [1, 65_534, 65_535, 65_536, u64::MAX] {
        assert_ne!(
            origin(Binding {
                instance,
                surface: 1
            }),
            0
        );
    }
    assert_ne!(origin(EDITOR), origin(MAIL));
}

#[test]
fn only_a_known_number_continues() {
    assert_eq!(Start::decide(Some(42), Some(0)), Start::Continue(42));
    assert_eq!(Start::decide(Some(42), Some(STATUS_ENOENT)), Start::Changed);
    assert_eq!(Start::decide(Some(42), Some(STATUS_ESTALE)), Start::Stale);
    for answer in [None, Some(STATUS_EIO), Some(STATUS_ENOSYS)] {
        assert_eq!(Start::decide(Some(42), answer), Start::Unknown);
    }
    // No copy, or one from an older CranOS. The service must not turn it into a valid one.
    for number in [None, Some(0)] {
        assert_eq!(Start::decide(number, Some(0)), Start::New);
        assert_eq!(Start::decide(number, None), Start::New);
    }
}

#[test]
fn a_lost_session_gets_a_notice() {
    let changed = Start::Changed.notice("Text Editor").unwrap();
    assert_eq!(
        changed,
        "Text Editor started fresh, because its files changed."
    );
    let stale = Start::Stale.notice("Text Editor").unwrap();
    assert_eq!(
        stale,
        "Text Editor started fresh, because its files may have changed."
    );
    assert!(
        Start::Unknown
            .notice("Text Editor")
            .unwrap()
            .starts_with("Text Editor started fresh.")
    );
    assert!(
        Start::New.notice("Text Editor").is_none()
            && Start::Continue(1).notice("Text Editor").is_none()
    );
}

#[test]
fn a_program_waits_for_the_check_of_its_files() {
    assert!(Question::goes_on(STATUS_EAGAIN));
    for status in [
        STATUS_OK,
        STATUS_ENOENT,
        STATUS_ESTALE,
        STATUS_EIO,
        STATUS_ENOSYS,
    ] {
        assert!(!Question::goes_on(status));
    }
    let mut question = Question::new(50);
    assert_eq!(question.notice("Mail", 49 + CHECK_NS), None);
    let notice = question.notice("Mail", 50 + CHECK_NS).unwrap();
    assert_eq!(
        notice,
        "CranOS checks the files of Mail. It opens after that."
    );
    assert_eq!(question.notice("Mail", u64::MAX), None);

    // An older service, and a proof without a comparison, send zeros.
    let mut reply = VfsMessage {
        status: STATUS_OK,
        arg0: 0,
        arg1: 0,
        aux0: 0,
        aux1: 0,
        payload: Vec::new(),
    };
    assert_eq!(compared("Mail", &reply), None);
    (reply.arg0, reply.arg1) = (412_900, 30_002);
    assert_eq!(
        compared("Mail", &reply).unwrap(),
        "Mail: CranOS compared 30002 entries of its home in 412 ms."
    );
}

#[test]
fn two_homes_have_two_copies() {
    let key = "apps/editor+venus";
    let a = app_slot(key, Some("/vol0/homes/a"));
    let b = app_slot(key, Some("/vol0/homes/b"));
    assert_ne!(a, b);
    assert_eq!(a, app_slot(key, Some("/vol0/homes/a")));
    // The copies of programs without a home folder keep their name.
    assert_eq!(app_slot(key, None), key);
    // The copy for a Temporary start never takes the place of the saved memory.
    let temporary = cranos_runtime::vm_snapshot::temporary_slot(key);
    assert!(temporary != a && temporary != key && temporary.starts_with(key));
    assert!(a.starts_with(key) && a != key);
    // The store takes 128 bytes. Two long keys with the same start stay apart.
    let long = "x".repeat(127);
    let slots = [
        app_slot(&format!("{long}1"), Some("/a")),
        app_slot(&format!("{long}2"), Some("/a")),
    ];
    assert!(slots[0] != slots[1] && slots.iter().all(|s| s.len() <= 128));
    // The end of the key and the start of the folder cannot swap.
    assert_ne!(app_slot("a/b", Some("c")), app_slot("a/", Some("bc")));
}

#[test]
fn a_copy_without_a_number_never_matches_a_program_with_a_home() {
    let image = SnapshotImage {
        size: 1 << 20,
        superblock_sha256: [1; 32],
    };
    let manifest = |number| SnapshotManifest {
        name: "app:a/b".into(),
        mem_mib: 512,
        tsc_hz: 1,
        vcpus: vec![Default::default()],
        device: Default::default(),
        chunks: Vec::new(),
        platform: Some(cranos_runtime::vm_snapshot::PlatformSnapshot {
            app_key: "a/b".into(),
            image,
            home_write_seq: number,
            ..Default::default()
        }),
    };
    let fits = |number, expected| manifest(number).matches_guest("a/b", image, expected, 512, 1);
    assert!(fits(42, Some(42)) && fits(0, None));
    // 0 also stands for a home image that the desktop could not read.
    assert!(!fits(0, Some(0)) && !fits(42, Some(0)) && !fits(0, Some(42)) && !fits(42, Some(43)));
    // The entry had a home when the program ended.
    assert!(!fits(42, None));
}
