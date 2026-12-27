use cranos_runtime::surface::Binding;
use cranos_runtime::unsaved_files::{
    EXT4_NAMES_AFTER, Loss, Time, Unsaved, UnsavedFiles, WRITTEN_AFTER, end_of, time,
};

const EDITOR: Binding = Binding {
    instance: 1,
    surface: 2,
};
const BROWSER: Binding = Binding {
    instance: 3,
    surface: 4,
};

fn lost(files: &mut UnsavedFiles, crash: Time) -> Vec<Loss> {
    files.take_lost(|vol| (vol == "vol0").then_some(crash))
}

fn names(losses: &[Loss]) -> Vec<(Binding, &str, bool)> {
    losses
        .iter()
        .map(|loss| (loss.guest, loss.path.as_str(), loss.more_files))
        .collect()
}

#[test]
fn a_change_is_lost_only_near_a_crash() {
    assert_eq!((time(0), time(99_999_999), time(100_000_000)), (1, 1, 2));
    assert!(end_of(time(99_999_999)) == 100_000_000 && end_of(time(100_000_000)) == 200_000_000);
    let old = Unsaved::at(100);
    assert!(!old.lost_at(99) && old.lost_at(100) && old.lost_at(99 + WRITTEN_AFTER));
    assert!(
        !old.lost_at(100 + WRITTEN_AFTER),
        "Linux wrote it by itself"
    );
    // The program went on after a crash that it did not hear of.
    assert!(
        Unsaved {
            first: 100,
            last: 3000
        }
        .lost_at(1500)
    );
    assert!(!Unsaved::NONE.lost_at(1));
}

#[test]
fn a_saved_file_gives_no_message() {
    let mut files = UnsavedFiles::new();
    // An editor writes a new file, saves it and gives it the old name.
    files.changed(EDITOR, "vol0", "/home/note.new", 10);
    files.saved(EDITOR, "vol0", "/home/note.new", 11);
    files.moved(
        EDITOR,
        "vol0",
        "/home/note.new",
        "/home/note",
        12,
        EXT4_NAMES_AFTER,
    );
    files.saved(EDITOR, "vol0", "/home", 13);
    assert_eq!(lost(&mut files, 13), []);

    // Without a save of the folder the disk has the new name only some seconds later.
    files.moved(
        EDITOR,
        "vol0",
        "/home/note.new",
        "/home/note",
        20,
        EXT4_NAMES_AFTER,
    );
    assert_eq!(lost(&mut files, 20 + EXT4_NAMES_AFTER), []);
    assert_eq!(
        names(&lost(&mut files, 21)),
        [(EDITOR, "/home/note", false)]
    );
    assert_eq!(lost(&mut files, 21), [], "one message");

    // The program changed the file again during the save.
    files.changed(EDITOR, "vol0", "/home/note", 40);
    files.saved(EDITOR, "vol0", "/home/note", 39);
    // A save of the folder does not save its files.
    files.saved(EDITOR, "vol0", "/home", 41);
    assert_eq!(
        names(&lost(&mut files, 41)),
        [(EDITOR, "/home/note", false)]
    );

    // At the end of any program the whole volume comes to the disk.
    files.changed(EDITOR, "vol0", "/home/note", 45);
    files.moved(BROWSER, "vol0", "/a", "/b", 45, EXT4_NAMES_AFTER);
    files.changed(EDITOR, "vol0", "/home/late", 46);
    files.changed(EDITOR, "vol1", "/other", 45);
    files.volume_saved("vol0", 46);
    assert_eq!(
        names(&files.take_lost(|_| Some(46))),
        [(EDITOR, "/home/late", true)],
        "vol1 had no sync"
    );

    // A deleted file needs no message.
    files.changed(EDITOR, "vol0", "/home/tmp/a", 50);
    files.changed(EDITOR, "vol0", "/home/tmp/b", 50);
    files.removed(EDITOR, "vol0", "/home/tmp/b");
    files.removed(EDITOR, "vol0", "/home/tm");
    assert_eq!(
        names(&lost(&mut files, 51)),
        [(EDITOR, "/home/tmp/a", false)]
    );
}

#[test]
fn each_program_gives_one_message_with_its_last_file() {
    let mut files = UnsavedFiles::new();
    files.changed(BROWSER, "vol0", "/homes/b/cache", 30);
    files.changed(BROWSER, "vol0", "/homes/b/history", 32);
    files.changed(BROWSER, "vol0", "/homes/b/log", 31);
    files.changed(EDITOR, "vol0", "/docs/page", 33);
    files.changed(EDITOR, "vol1", "/other", 34);
    assert_eq!(files.nameless(), [BROWSER, EDITOR]);
    files.name(BROWSER, "Browser");
    // A program can end before the crash. Another file of it gets the known name.
    files.changed(BROWSER, "vol0", "/homes/b/cookies", 31);
    assert_eq!(files.nameless(), [EDITOR]);

    let losses = lost(&mut files, 40);
    assert_eq!(
        names(&losses),
        [
            (BROWSER, "/homes/b/history", true),
            (EDITOR, "/docs/page", false)
        ]
    );
    assert_eq!(
        (losses[0].program.as_deref(), losses[1].program.as_deref()),
        (Some("Browser"), None)
    );
    // The other disk had no crash.
    let other = files.take_lost(|vol| (vol == "vol1").then_some(40));
    assert_eq!(names(&other), [(EDITOR, "/other", false)]);
}

#[test]
fn a_program_that_ran_two_times_is_in_the_answer_once() {
    let mut files = UnsavedFiles::new();
    for (guest, path) in [(EDITOR, "/docs/old"), (BROWSER, "/docs/new")] {
        files.changed(guest, "vol0", path, 30 + guest.instance as Time);
        files.name(guest, "Editor");
    }
    assert_eq!(names(&lost(&mut files, 40)), [(BROWSER, "/docs/new", true)]);
}

#[test]
fn a_program_with_many_files_keeps_the_list_short() {
    let mut files = UnsavedFiles::new();
    files.changed(EDITOR, "vol0", "/page", 1);
    for n in 0..500 {
        files.changed(BROWSER, "vol0", &format!("/cache/{n}"), 2 + n);
    }
    files.moved(BROWSER, "vol0", "/cache", "/old", 502, EXT4_NAMES_AFTER);
    let losses = lost(&mut files, 502);
    assert_eq!(
        names(&losses),
        [(EDITOR, "/page", false), (BROWSER, "/old", true)]
    );
}
