use std::collections::BTreeMap;

use cranos_runtime::document::{
    Document, HIDDEN, Plan, Step, beside, grant_number, grant_place, hidden_start,
};
use cranos_runtime::unsaved_files::Unsaved;
use cranos_runtime::vfs_bridge::{
    STATUS_EACCES, STATUS_EEXIST, STATUS_EINVAL, STATUS_EIO, STATUS_ENOENT, STATUS_ENOSPC,
    Vfs2Request,
};

const EXCL: u32 = 0o200;
const TRUNC: u32 = 0o1000;

type Files = BTreeMap<String, String>;

struct Folder {
    disk: Files,
    doc: Document,
    full: bool,
    mute: bool,
    cleans: bool,
}

impl Folder {
    fn new() -> Self {
        let disk = [("note.txt", "old"), ("other.txt", "secret")];
        Self {
            disk: disk.map(|(n, t)| (n.into(), t.into())).into(),
            doc: Document::new("note.txt", "note.txt", 7),
            full: false,
            mute: false,
            cleans: true,
        }
    }

    fn run(
        &mut self,
        plan: Result<Plan, i16>,
        same: impl FnOnce(&mut Files, &str),
    ) -> Result<(), i16> {
        let result = plan.and_then(|plan| self.step(plan, same));
        if self.cleans {
            for hidden in self.doc.take_waste() {
                assert!(hidden.starts_with(HIDDEN));
                self.disk.remove(&hidden);
            }
        }
        result
    }

    fn step(&mut self, plan: Plan, same: impl FnOnce(&mut Files, &str)) -> Result<(), i16> {
        let mut kept = false;
        match plan.step {
            Step::Nothing => {}
            _ if self.full && !matches!(plan.step, Step::Remove(_)) => {
                self.doc.refused(&plan.change);
                return Err(STATUS_ENOSPC);
            }
            Step::Same(name) => same(&mut self.disk, &name),
            Step::Create(name) => {
                assert!(name.starts_with(HIDDEN));
                assert!(self.disk.insert(name, String::new()).is_none());
            }
            Step::Remove(name) => {
                assert!(name.starts_with(HIDDEN));
                self.disk.remove(&name).unwrap();
            }
            Step::Replace { hidden, keep_old } => {
                let new = self.disk.remove(&hidden).unwrap();
                let old = self.disk.insert("note.txt".into(), new).unwrap();
                if keep_old {
                    self.disk.insert(hidden, old);
                    kept = true;
                }
            }
        }
        if self.mute {
            return Err(STATUS_EIO);
        }
        self.doc.done(plan.change, kept);
        Ok(())
    }

    fn create(&mut self, name: &str, flags: u32) -> Result<(), i16> {
        let plan = self.doc.plan(
            name,
            &Vfs2Request::Create {
                path: String::new(),
                mode: 0o644,
                flags,
            },
        );
        self.run(plan, |disk, real| {
            if flags & TRUNC != 0 {
                disk.insert(real.into(), String::new());
            }
        })
    }

    fn write(&mut self, name: &str, text: &str) -> Result<(), i16> {
        let request = Vfs2Request::Write {
            path: String::new(),
            offset: 0,
            flags: 0,
            data: Vec::new(),
            unsaved: Unsaved::NONE,
        };
        let plan = self.doc.plan(name, &request);
        self.run(plan, |disk, real| {
            disk.get_mut(real).unwrap().push_str(text)
        })
    }

    fn unlink(&mut self, name: &str) -> Result<(), i16> {
        let plan = self.doc.plan(
            name,
            &Vfs2Request::Unlink {
                path: String::new(),
            },
        );
        self.run(plan, |_, _| panic!("a delete reached the volume"))
    }

    fn rename(&mut self, from: &str, to: &str, flags: u32) -> Result<(), i16> {
        let plan = self.doc.plan_rename(from, to, flags);
        self.run(plan, |_, _| panic!("a rename without a hidden name"))
    }

    fn flush(&mut self, name: &str) -> Result<(), i16> {
        let plan = self.doc.plan(
            name,
            &Vfs2Request::Fsync {
                path: String::new(),
                unsaved: Unsaved::NONE,
            },
        );
        self.run(plan, |_, _| {})
    }

    fn read(&mut self, name: &str) -> Result<String, i16> {
        let request = Vfs2Request::Read {
            path: String::new(),
            offset: 0,
            max_len: 9,
            unsaved: Unsaved::NONE,
        };
        match self.doc.plan(name, &request)?.step {
            Step::Same(real) => Ok(self.disk[&real].clone()),
            step => panic!("{step:?}"),
        }
    }

    fn on_disk(&self) -> &str {
        &self.disk["note.txt"]
    }

    fn view(&mut self) -> Files {
        let names: Vec<String> = self.doc.list().into_iter().map(String::from).collect();
        names
            .into_iter()
            .map(|n| (n.clone(), self.read(&n).unwrap()))
            .collect()
    }

    fn end(mut self) -> Files {
        for hidden in self.doc.end() {
            self.disk.remove(&hidden);
        }
        self.disk
    }
}

fn after(text: &str) -> Files {
    [("note.txt", text), ("other.txt", "secret")]
        .map(|(n, t)| (n.into(), t.into()))
        .into()
}

#[test]
fn a_new_file_replaces_the_document_only_when_it_is_complete() {
    let mut f = Folder::new();
    f.create(".note.txt.tmp", EXCL).unwrap();
    f.write(".note.txt.tmp", "new").unwrap();
    f.flush(".note.txt.tmp").unwrap();
    assert_eq!(f.on_disk(), "old");
    f.rename(".note.txt.tmp", "note.txt", 0).unwrap();
    assert_eq!(f.on_disk(), "new");
    assert_eq!(f.view().len(), 1);
    assert_eq!(f.end(), after("new"));
}

#[test]
fn the_document_stays_while_a_program_moves_it_away_and_writes_a_new_one() {
    let mut f = Folder::new();
    f.rename("note.txt", "note.txt~", 0).unwrap();
    assert_eq!(f.on_disk(), "old");
    assert_eq!(f.read("note.txt"), Err(STATUS_ENOENT));
    assert_eq!(
        f.write("note.txt~", "x"),
        Err(STATUS_EACCES),
        "the only old copy"
    );
    f.create("note.txt", EXCL).unwrap();
    f.write("note.txt", "ne").unwrap();
    assert_eq!(f.on_disk(), "old");
    f.write("note.txt", "w").unwrap();
    f.flush("note.txt").unwrap();
    assert_eq!(f.on_disk(), "new");
    assert_eq!(f.read("note.txt~").unwrap(), "old");
    f.unlink("note.txt~").unwrap();
    assert_eq!(f.end(), after("new"));
}

#[test]
fn a_full_disk_leaves_the_old_document() {
    let mut f = Folder::new();
    f.rename("note.txt", "note.txt~", 0).unwrap();
    f.create("note.txt", EXCL).unwrap();
    f.full = true;
    assert_eq!(f.write("note.txt", "new"), Err(STATUS_ENOSPC));
    assert_eq!(f.flush("note.txt"), Err(STATUS_ENOSPC));
    // The program puts its old file back.
    f.rename("note.txt~", "note.txt", 0).unwrap();
    assert_eq!(f.view(), [("note.txt".into(), "old".into())].into());
    assert_eq!(f.end(), after("old"));

    let mut f = Folder::new();
    f.create("t", EXCL).unwrap();
    f.write("t", "ne").unwrap();
    f.full = true;
    assert_eq!(f.rename("t", "note.txt", 0), Err(STATUS_ENOSPC));
    assert_eq!(f.on_disk(), "old");
    assert_eq!(f.read("t").unwrap(), "ne");
    assert_eq!(f.end(), after("old"));
}

#[test]
fn an_interrupted_save_leaves_the_old_document() {
    let mut f = Folder::new();
    f.unlink("note.txt").unwrap();
    f.create("note.txt", EXCL).unwrap();
    f.write("note.txt", "half").unwrap();
    f.create(".~lock.note.txt#", EXCL).unwrap();
    assert_eq!(f.end(), after("old"));

    // The guest ended before the answer to its last request. The new file still goes.
    let mut f = Folder::new();
    let request = Vfs2Request::Create {
        path: String::new(),
        mode: 0o644,
        flags: EXCL,
    };
    let Step::Create(hidden) = f.doc.plan("t", &request).unwrap().step else {
        panic!()
    };
    f.disk.insert(hidden, String::new());
    assert_eq!(f.end(), after("old"));
}

#[test]
fn a_program_sees_and_changes_no_other_file() {
    let mut f = Folder::new();
    for name in ["other.txt", "../other.txt", ".", "..", "", "a/b"] {
        assert_eq!(f.read(name), Err(STATUS_ENOENT));
        assert_eq!(f.unlink(name), Err(STATUS_ENOENT));
        assert_eq!(f.rename(name, "note.txt", 0), Err(STATUS_ENOENT));
    }
    for name in ["../other.txt", ".", "..", "", "a/b"] {
        assert_eq!(f.create(name, 0), Err(STATUS_EINVAL));
        assert_eq!(f.rename("note.txt", name, 0), Err(STATUS_EINVAL));
    }
    f.create("other.txt", TRUNC).unwrap();
    f.write("other.txt", "mine").unwrap();
    assert_eq!(f.disk["other.txt"], "secret");
    assert_eq!(f.create("other.txt", EXCL), Err(STATUS_EEXIST));
    assert_eq!(f.rename("other.txt", "note.txt", 1), Err(STATUS_EEXIST));
    assert_eq!(
        f.rename("other.txt", "note.txt", 2),
        Err(STATUS_EINVAL),
        "a swap"
    );
    let folder = Vfs2Request::Mkdir {
        path: String::new(),
        mode: 0o755,
    };
    assert_eq!(f.doc.plan("d", &folder), Err(STATUS_EACCES));
    let link = Vfs2Request::Symlink {
        link_path: String::new(),
        target: "/".into(),
    };
    assert_eq!(f.doc.plan("l", &link), Err(STATUS_EACCES));
    assert_eq!(f.end(), after("old"));
}

#[test]
fn the_person_opens_a_document_again_that_the_program_deleted() {
    let mut f = Folder::new();
    f.rename("note.txt", "gone", 0).unwrap();
    f.doc.show_again();
    assert_eq!(f.view(), [("note.txt".into(), "old".into())].into());
}

#[test]
fn a_program_cannot_fill_the_folder_with_files() {
    let mut f = Folder::new();
    let made = (0..99)
        .take_while(|n| f.create(&format!("f{n}"), EXCL).is_ok())
        .count();
    assert_eq!((made, f.create("one-more", EXCL)), (16, Err(STATUS_ENOSPC)));
    assert_eq!(f.end(), after("old"));

    // Files without a name count too.
    let mut f = Folder::new();
    f.cleans = false;
    let made = (0..999)
        .take_while(|_| f.create("a", 0).is_ok() && f.rename("a", "b", 0).is_ok())
        .count();
    assert!((16..64).contains(&made), "{made}");
    assert_eq!(f.end(), after("old"));
}

#[test]
fn a_program_with_a_backup_file_can_save_all_day() {
    let mut f = Folder::new();
    for n in 0..200 {
        f.rename("note.txt", "note.txt~", 0).unwrap();
        f.create("note.txt", EXCL).unwrap();
        f.write("note.txt", &n.to_string()).unwrap();
        f.flush("note.txt").unwrap();
        assert!(f.disk.len() <= 3, "{:?}", f.disk);
    }
    assert_eq!(f.on_disk(), "199");
    assert_eq!(f.read("note.txt~").unwrap(), "198");
    assert_eq!(f.end(), after("199"));

    // A full disk refuses many new files, or many answers get lost. A save works again after that.
    for (full, status) in [(true, STATUS_ENOSPC), (false, STATUS_EIO)] {
        let mut f = Folder::new();
        (f.full, f.mute) = (full, !full);
        for _ in 0..200 {
            assert_eq!(f.create("t", EXCL), Err(status));
            assert!(f.disk.len() <= 3, "{:?}", f.disk);
        }
        (f.full, f.mute) = (false, false);
        f.create("t", EXCL).unwrap();
        f.write("t", "new").unwrap();
        f.rename("t", "note.txt", 0).unwrap();
        assert_eq!(f.end(), after("new"));
    }
}

#[test]
fn the_folder_behaves_like_a_usual_folder() {
    let names = ["note.txt", "note.txt~", "t", "other.txt"];
    let mut seed = 0x9e37_79b9_7f4a_7c15u64;
    let mut random = move |n: usize| {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        (seed >> 20) as usize % n
    };
    let mut done = 0;
    for _ in 0..3000 {
        let mut f = Folder::new();
        let mut usual: Files = [("note.txt".into(), "old".into())].into();
        for n in 0..40 {
            let (a, b) = (names[random(4)], names[random(4)]);
            f.full = random(8) == 0;
            let text = format!("{n},");
            let (result, wanted) = match random(6) {
                0 => {
                    let flags = [0, EXCL, TRUNC][random(3)];
                    let wanted = if flags == EXCL && usual.contains_key(a) {
                        Err(STATUS_EEXIST)
                    } else {
                        Ok(())
                    };
                    let result = f.create(a, flags);
                    if result.is_ok() && (flags == TRUNC || !usual.contains_key(a)) {
                        usual.insert(a.into(), String::new());
                    }
                    (result, wanted)
                }
                1 | 2 => {
                    let wanted = usual.get(a).map(|_| ()).ok_or(STATUS_ENOENT);
                    let result = f.write(a, &text);
                    if result.is_ok() {
                        usual.get_mut(a).unwrap().push_str(&text);
                    }
                    (result, wanted)
                }
                3 => {
                    let result = f.unlink(a);
                    let wanted = usual.get(a).map(|_| ()).ok_or(STATUS_ENOENT);
                    if result.is_ok() {
                        usual.remove(a);
                    }
                    (result, wanted)
                }
                4 => {
                    let result = f.rename(a, b, 0);
                    let wanted = usual.get(a).map(|_| ()).ok_or(STATUS_ENOENT);
                    if result.is_ok() {
                        let text = usual.remove(a).unwrap();
                        usual.insert(b.into(), text);
                    }
                    (result, wanted)
                }
                _ => (f.flush(a), usual.get(a).map(|_| ()).ok_or(STATUS_ENOENT)),
            };
            // A full disk and the only old copy are the two extra reasons for a refusal.
            assert!(
                result == wanted || matches!(result, Err(STATUS_ENOSPC | STATUS_EACCES)),
                "{result:?} {wanted:?}"
            );
            done += usize::from(result.is_ok());
            assert_eq!(f.view(), usual);
            assert!(f.disk.contains_key("note.txt"));
            assert_eq!(f.disk["other.txt"], "secret");
        }
        assert_eq!(
            f.end().keys().collect::<Vec<_>>(),
            ["note.txt", "other.txt"]
        );
    }
    assert!(done > 40_000, "{done}");
}

#[test]
fn hidden_names_belong_to_one_document_and_one_session() {
    let doc = Document::new("n_te.txt", "nöte.txt", 7);
    let mine = format!("{}{:016x}-1", hidden_start("nöte.txt"), 7);
    assert!(doc.owns(&mine) && doc.real() == "nöte.txt" && doc.list() == ["n_te.txt"]);
    let other = format!("{}{:016x}-1", hidden_start("nöte.txt"), 8);
    assert!(!doc.owns(&other) && !doc.owns("note.txt"));
    assert_ne!(hidden_start("a"), hidden_start("b"));
    assert_eq!(grant_place("/grants/12/a b.txt"), Some((12, "a b.txt")));
    assert_eq!(grant_place("/grants/12"), Some((12, "")));
    for path in [
        "/grants",
        "/grants/x/a",
        "/grants/1/a/b",
        "/mounts/1/a",
        "/",
    ] {
        assert_eq!(grant_place(path), None, "{path}");
    }
}

#[test]
fn the_right_ends_after_the_last_change() {
    let mut doc = Document::new("note.txt", "note.txt", 7);
    // Nothing runs, so the document ends at once.
    assert!(doc.stop() && doc.is_stopped());

    let mut doc = Document::new("note.txt", "note.txt", 7);
    doc.began();
    assert!(!doc.ended());
    doc.began();
    assert!(!doc.stop() && doc.is_stopped());
    assert!(doc.ended());

    // The person opens the document again before the last change ends.
    let mut doc = Document::new("note.txt", "note.txt", 7);
    doc.began();
    assert!(!doc.stop());
    doc.show_again();
    assert!(!doc.is_stopped() && !doc.ended());
}

#[test]
fn two_plans_for_one_request_change_the_names_once() {
    let mut doc = Document::new("note.txt", "note.txt", 7);
    let path = || String::from("/grants/1/new");
    let create = Vfs2Request::Create {
        path: path(),
        mode: 0o644,
        flags: 0,
    };
    // The processor of the guest could not send the first plan.
    let first = doc.plan("new", &create).unwrap();
    let second = doc.plan("new", &create).unwrap();
    assert_ne!(first.step, second.step);
    assert_eq!(doc.list(), ["note.txt"]);
    doc.done(second.change, false);
    assert_eq!(doc.list(), ["note.txt", "new"]);
    // The file of the first plan can exist, so somebody deletes it.
    let Step::Create(unused) = first.step else {
        panic!()
    };
    assert_eq!(doc.take_waste(), [unused]);

    let rename = |doc: &mut Document| doc.plan_rename("new", "note.txt", 0).unwrap();
    assert_eq!(rename(&mut doc), rename(&mut doc));
    let unlink = Vfs2Request::Unlink { path: path() };
    assert_eq!(
        doc.plan("new", &unlink).unwrap(),
        doc.plan("new", &unlink).unwrap()
    );
    assert_eq!(doc.list(), ["note.txt", "new"]);
}

#[test]
fn a_file_has_the_same_address_after_each_start() {
    let (secret, disk) = ([7; 32], [1; 16]);
    let number = grant_number(&secret, &disk, "/docs/letter.odt");
    assert_eq!(number, grant_number(&secret, &disk, "/docs/letter.odt"));
    // Another file, volume or installation gives another number.
    let others = [
        grant_number(&secret, &disk, "/docs/letter2.odt"),
        grant_number(&secret, &[2; 16], "/docs/letter.odt"),
        grant_number(&[8; 32], &disk, "/docs/letter.odt"),
        grant_number(&secret, &[], "/docs/letter.odt"),
    ];
    assert!(!others.contains(&number), "{number} {others:?}");
    // The end of a volume number is not the start of a path.
    assert_ne!(
        grant_number(&secret, b"ab", "c"),
        grant_number(&secret, b"a", "bc")
    );
    // An address in a guest takes this number.
    assert!((1..1 << 53).contains(&number));
    assert_eq!(
        grant_place(&format!("/grants/{number}/letter.odt")),
        Some((number, "letter.odt"))
    );
    assert!(cranos_runtime::linux_app::is_safe_grant_open_path(
        &format!("/grants/{number}/letter.odt")
    ));
}

#[test]
fn a_new_text_of_the_desktop_starts_beside_the_file() {
    let (folder, draft) = beside("/vol0/homes/a b/note.txt", 7).unwrap();
    assert_eq!(&draft[..folder], "/vol0/homes/a b");
    // A later session of a document finds this file after a loss of power.
    assert!(draft[folder + 1..].starts_with(&hidden_start("note.txt")));
    assert_ne!(beside("/vol0/homes/a b/note.txt", 8).unwrap().1, draft);
    assert_eq!(beside("/vol0/note.txt", 7).unwrap().0, "/vol0".len());
    for path in [
        "/vol0",
        "/vol0/",
        "/vol0/homes/",
        "/vol0/homes/..",
        "/vol0/.",
        "note.txt",
        "",
    ] {
        assert_eq!(beside(path, 7), None, "{path}");
    }
}
