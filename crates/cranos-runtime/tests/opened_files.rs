//! The files that a program finds again after its next start.

use cranos_runtime::opened_files::{KEEP_SECONDS, MAX_BYTES, MAX_FILES, OpenedFile, OpenedFiles};

const WRITER: &str = "office/writer";
const BROWSER: &str = "pkg_firefox/firefox";
const NOW: u64 = 1_800_000_000;

fn file(number: u64, opened_at: u64) -> OpenedFile {
    let path = format!("/docs/letter {number}.odt");
    OpenedFile { volume: vec![1; 16], path, mark: vec![number as u8, 9], number, opened_at }
}

fn numbers(files: &OpenedFiles, program: &str, now: u64) -> Vec<u64> {
    files.of(program, now).map(|file| file.number).collect()
}

#[test]
fn each_program_has_its_own_files() {
    let mut files = OpenedFiles::new();
    assert!(files.opened(WRITER, file(1, NOW)));
    assert!(files.opened(BROWSER, file(2, NOW + 1)));
    assert!(files.opened(WRITER, file(3, NOW + 2)));
    assert_eq!(numbers(&files, WRITER, NOW + 2), [3, 1]);
    assert_eq!(files.find(&[BROWSER.into()], 2, NOW + 2), Some(&file(2, NOW + 1)));
    assert_eq!(files.programs(), [WRITER, BROWSER]);
    assert!(files.opened(BROWSER, OpenedFile { mark: vec![8], ..file(2, NOW + 1) }), "a new file with the old name");
    files.opened(BROWSER, file(2, NOW + 1));
    // A program finds no file of another one. One guest can run more programs.
    assert_eq!(files.find(&[BROWSER.into()], 1, NOW + 2), None);
    assert_eq!(files.find(&[], 1, NOW + 2), None);
    assert!(files.find(&[BROWSER.into(), WRITER.into()], 1, NOW + 2).is_some());
}

#[test]
fn the_last_fifty_files_stay_for_thirty_days() {
    let mut files = OpenedFiles::new();
    files.opened(BROWSER, file(1, NOW));
    for number in 1..=MAX_FILES as u64 + 1 {
        files.opened(WRITER, file(number, NOW));
    }
    let kept = numbers(&files, WRITER, NOW);
    assert_eq!((kept.len(), kept[0], kept[MAX_FILES - 1]), (MAX_FILES, 51, 2));
    assert_eq!(numbers(&files, BROWSER, NOW), [1], "the files of another program do not count");
    // An open of a file that is there makes it the newest one.
    assert!(!files.opened(WRITER, file(2, NOW + 5)), "the disk already has this file");
    let kept = numbers(&files, WRITER, NOW + 5);
    assert_eq!((kept.len(), kept[0]), (MAX_FILES, 2));

    let last_day = NOW + KEEP_SECONDS;
    assert_eq!(numbers(&files, WRITER, last_day).len(), MAX_FILES);
    assert_eq!(numbers(&files, WRITER, last_day + 1), [2]);
    // A clock that is behind keeps the files.
    assert_eq!(numbers(&files, WRITER, 0).len(), MAX_FILES);
    files.opened(WRITER, file(60, last_day + 1));
    assert_eq!(numbers(&files, WRITER, NOW), [60, 2]);
}

#[test]
fn the_person_takes_a_file_away() {
    let mut files = OpenedFiles::new();
    files.opened(WRITER, file(1, NOW));
    files.opened(BROWSER, file(1, NOW));
    assert!(files.forget(WRITER, 1));
    assert!(!files.forget(WRITER, 1));
    assert_eq!((numbers(&files, WRITER, NOW), numbers(&files, BROWSER, NOW)), (vec![], vec![1]));
    assert!(files.remove_program(BROWSER));
    assert!(!files.remove_program(BROWSER));
    assert_eq!(files, OpenedFiles::new());
}

#[test]
fn a_changed_setting_keeps_the_files_and_another_program_gets_none() {
    let mut files = OpenedFiles::new();
    files.opened(WRITER, file(1, NOW));
    let venus = format!("{WRITER}+venus");
    assert!(files.rename_program(WRITER, &venus));
    assert_eq!((numbers(&files, WRITER, NOW), numbers(&files, &venus, NOW)), (vec![], vec![1]));
    assert!(files.rename_program(&venus, BROWSER));
    assert_eq!(files, OpenedFiles::new());
    assert!(!files.rename_program(WRITER, BROWSER));
}

#[test]
fn a_save_gives_the_file_a_new_mark() {
    let mut files = OpenedFiles::new();
    files.opened(WRITER, file(1, NOW));
    files.opened(BROWSER, file(1, NOW));
    assert!(files.saved(WRITER, 1, vec![7, 7]));
    assert!(!files.saved(WRITER, 1, vec![7, 7]));
    assert!(!files.saved(WRITER, 2, vec![7, 7]));
    assert!(!files.saved(WRITER, 1, Vec::new()));
    assert_eq!(files.of(WRITER, NOW).next().unwrap().mark, [7, 7]);
    // The person opened the old file in the other program, and this is a new one.
    assert_eq!(files.of(BROWSER, NOW).next().unwrap().mark, [1, 9]);
}

#[test]
fn a_file_without_a_mark_does_not_stay() {
    let mut files = OpenedFiles::new();
    let wrong = [
        OpenedFile { volume: Vec::new(), ..file(1, NOW) },
        OpenedFile { mark: Vec::new(), ..file(1, NOW) },
        OpenedFile { path: "docs".into(), ..file(1, NOW) },
        OpenedFile { path: "/two\nlines".into(), ..file(1, NOW) },
    ];
    for file in wrong {
        assert!(!files.opened(WRITER, file.clone()), "{file:?}");
    }
    assert_eq!(files, OpenedFiles::new());
}

#[test]
fn the_list_survives_a_restart_and_damage() {
    let mut files = OpenedFiles::new();
    for number in 1..4 {
        files.opened(WRITER, file(number, NOW));
    }
    let bytes = files.encode();
    assert_eq!(OpenedFiles::decode(&bytes), files);

    let text = String::from_utf8(bytes).unwrap();
    let damaged = text.replacen("\t2\t", "\tx\t", 1);
    assert_eq!(numbers(&OpenedFiles::decode(damaged.as_bytes()), WRITER, NOW), [3, 1]);
    assert_eq!(numbers(&OpenedFiles::decode(&text.as_bytes()[..text.len() - 40]), WRITER, NOW), [3, 2]);
    for other in ["", "cranos opened files 2\n1\t1\t01\t01\ta/b\t/x\n", "\u{0}\u{0}"] {
        assert_eq!(OpenedFiles::decode(other.as_bytes()), OpenedFiles::new());
    }
    assert_eq!(OpenedFiles::decode(&[0xff, 0xfe]), OpenedFiles::new());

    // Many programs with long paths cannot fill the boot volume.
    let mut many = OpenedFiles::new();
    for program in 0..40 {
        for number in 0..MAX_FILES as u64 {
            let path = format!("/{number}{}", "long ".repeat(80));
            many.opened(&format!("p/{program}"), OpenedFile { path, ..file(number, NOW) });
        }
    }
    let bytes = many.encode();
    assert!(bytes.len() <= MAX_BYTES);
    assert_eq!(numbers(&OpenedFiles::decode(&bytes), "p/39", NOW).len(), MAX_FILES);
}
