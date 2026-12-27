use std::collections::{BTreeMap, BTreeSet};
use std::future::Future;
use std::sync::Mutex;

use cranos_runtime::file_ops::downloads::{self, Home, Program, Target};
use cranos_runtime::file_ops::rules::{
    self, Access, HIBERFILE_BYTES, Hiberfile, Partition, WINDOWS_SLEEPS, access, windows_sleeps,
};
use cranos_runtime::file_ops::select::{Pick, Selection};
use cranos_runtime::file_ops::{
    Ask, Change, Claim, Clash, Done, Fault, Place, Progress, Request, Seen, Storage, Volume, Way,
    cause, is_unfinished, names, run,
};
use cranos_runtime::sleeping_linux::{ASLEEP, Closed};
use cranos_runtime::storage_rpc::VfsMessage;
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::text_edit::{EditKey, Rules};
use cranos_runtime::vfs_bridge::*;

const ELOOP: i16 = -40;
const DATE: &str = "2026-12-23T18:00:00";

#[derive(Clone, Debug, PartialEq, Eq)]
enum Node {
    Folder,
    File(Vec<u8>, bool),
    Link(String),
}

type Tree = BTreeMap<String, Node>;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Trouble {
    Status(i16),
    LostBefore,
    LostAfter,
    Late,
    Cancel,
    Broken,
    ReadOnly,
    Pull(&'static str),
    Edit,
}

const EDITED: &str = "/vol0/from/b/deep";
const PULLED: &str = "The USB stick is not there any more.";

#[derive(Default)]
struct State {
    tree: Tree,
    requests: usize,
    trouble: Option<(usize, Trouble)>,
    history: Vec<Tree>,
    cancelled: bool,
    lost: bool,
    broken: bool,
    read_only: bool,
    pulled: Option<&'static str>,
    loose: BTreeSet<String>,
    late: Option<Request>,
    free: Option<u64>,
    progress: Vec<Progress>,
    looks: Vec<String>,
}

struct Fake {
    state: Mutex<State>,
    volumes: Vec<Volume>,
    claims: Vec<Claim>,
    hiberfile: Hiberfile,
}

fn volume(name: &str, fs: FsKind) -> Volume {
    Volume {
        name: name.into(),
        fs,
        access: Access::Write,
        mounted: true,
    }
}

impl Fake {
    fn new(files: &[&str]) -> Self {
        let mut tree: Tree = ["/vol0", "/vol1", "/ntfs0", "/ntfs1", "/btrfs0"]
            .map(|root| (root.into(), Node::Folder))
            .into();
        for file in files {
            add(&mut tree, file);
        }
        Self {
            state: Mutex::new(State {
                tree,
                ..Default::default()
            }),
            volumes: vec![
                volume("vol0", FsKind::Ext4),
                volume("vol1", FsKind::Ext4),
                volume("ntfs0", FsKind::Ntfs),
                volume("ntfs1", FsKind::Ntfs),
                volume("btrfs0", FsKind::Btrfs),
            ],
            claims: Vec::new(),
            hiberfile: Hiberfile::Missing,
        }
    }

    fn trouble(self, at: usize, trouble: Trouble) -> Self {
        self.state.lock().unwrap().trouble = Some((at, trouble));
        self
    }

    fn claim(mut self, path: &str, running: bool) -> Self {
        self.claims.push(Claim {
            place: place(path),
            label: "Editor".into(),
            running,
        });
        self
    }

    fn run(&self, change: Change) -> Result<Done, String> {
        let result = now(run(self, &change));
        let mut state = self.state.lock().unwrap();
        let late = state.late.take();
        state.finish(late);
        result
    }

    fn tree(&self) -> Tree {
        self.state.lock().unwrap().tree.clone()
    }

    fn paths(&self) -> Vec<String> {
        self.tree()
            .into_keys()
            .filter(|path| path.matches('/').count() > 1)
            .collect()
    }

    fn text(&self, path: &str) -> String {
        match self.tree().get(path) {
            Some(Node::File(data, _)) => String::from_utf8_lossy(data).into(),
            other => panic!("{path} is {other:?}"),
        }
    }
}

fn add(tree: &mut Tree, file: &str) {
    let (path, node) = match file.split_once(" -> ") {
        Some((path, target)) => (path, Node::Link(target.into())),
        None if file.ends_with('/') => (file.trim_end_matches('/'), Node::Folder),
        None => (file, Node::File(file.as_bytes().to_vec(), true)),
    };
    for (at, _) in path.match_indices('/').skip(1) {
        tree.entry(path[..at].into()).or_insert(Node::Folder);
    }
    tree.insert(path.into(), node);
}

fn now<T>(work: impl Future<Output = T>) -> T {
    cranos_runtime::drive(work, || Ok(()))
}

fn place(path: &str) -> Place {
    Place::parse(path).unwrap()
}

fn seen(tree: &Tree, path: &str) -> Seen {
    Seen {
        place: place(path),
        is_dir: Some(tree.get(path) == Some(&Node::Folder)),
        size: None,
    }
}

fn below<'a>(tree: &'a Tree, folder: &str) -> Vec<&'a String> {
    let start = format!("{folder}/");
    tree.keys()
        .filter(|path| path.starts_with(&start))
        .collect()
}

impl State {
    fn finish(&mut self, late: Option<Request>) {
        if let Some(late) = late {
            let _ = self.answer(&late);
            let tree = self.tree.clone();
            self.history.push(tree);
        }
    }

    fn find(&self, path: &[u8], base: u32) -> Result<String, i16> {
        let path = String::from_utf8(path.to_vec()).unwrap();
        let volume = path[1..].find('/').map_or(path.len(), |at| at + 1);
        assert_eq!(
            base as usize, volume,
            "the request for {path} can leave the volume"
        );
        assert!(path.len() <= 512, "{path}");
        for (at, _) in path.match_indices('/').skip(1) {
            match self.tree.get(&path[..at]) {
                Some(Node::Folder) => {}
                Some(Node::Link(_)) => return Err(ELOOP),
                Some(Node::File(..)) => return Err(STATUS_ENOTDIR),
                None => return Err(STATUS_ENOENT),
            }
        }
        Ok(path)
    }

    fn answer(&mut self, request: &Request) -> Result<VfsMessage, i16> {
        let reply = self.apply(request)?;
        let has_more = matches!(request.op, OP_RENAME | OP_WRITE | OP_SYMLINK);
        let len = if has_more {
            request.aux0 as usize
        } else {
            request.payload.len()
        };
        let path = String::from_utf8(request.payload[..len].to_vec()).unwrap();
        let parent = |path: &str| path.rsplit_once('/').unwrap().0.to_string();
        let volume = |path: &str| path.split('/').nth(1).unwrap().to_string();
        match request.op {
            OP_CREATE | OP_MKDIR | OP_SYMLINK => {
                self.loose.insert(path);
            }
            OP_FSYNC => self.loose.retain(|entry| parent(entry) != path),
            OP_RENAME => {
                let to = String::from_utf8(request.payload[len..].to_vec()).unwrap();
                let moved = |entry: &String| {
                    entry
                        .strip_prefix(&format!("{path}/"))
                        .map_or(entry.clone(), |rest| format!("{to}/{rest}"))
                };
                self.loose = self
                    .loose
                    .iter()
                    .filter(|entry| **entry != path)
                    .map(moved)
                    .collect();
                self.loose.insert(to);
            }
            OP_UNLINK | OP_RMDIR => {
                self.loose.retain(|entry| *entry != path);
                let other = self
                    .loose
                    .iter()
                    .find(|entry| volume(entry) != volume(&path));
                assert_eq!(
                    other, None,
                    "{path} goes away before the other disk holds its copy"
                );
            }
            _ => {}
        }
        Ok(reply)
    }

    fn apply(&mut self, request: &Request) -> Result<VfsMessage, i16> {
        let mut reply = VfsMessage {
            status: 0,
            arg0: 0,
            arg1: 0,
            aux0: 0,
            aux1: 0,
            payload: Vec::new(),
        };
        let payload = &request.payload;
        if request.op == OP_RENAME {
            assert_eq!(request.arg1, 1, "a rename must not replace an entry");
            let (from, to) = payload.split_at(request.aux0 as usize);
            let (from, to) = (
                self.find(from, request.aux1 & 0xffff)?,
                self.find(to, request.aux1 >> 16)?,
            );
            if !self.tree.contains_key(&from) {
                return Err(STATUS_ENOENT);
            }
            if self.tree.contains_key(&to) {
                return Err(STATUS_EEXIST);
            }
            // The folder `part` is a file system of its own.
            if from.contains("/part/") != to.contains("/part/") {
                return Err(STATUS_EXDEV);
            }
            if to.starts_with(&format!("{from}/")) {
                return Err(STATUS_EINVAL);
            }
            for path in below(&self.tree.clone(), &from) {
                let node = self.tree.remove(path).unwrap();
                self.tree
                    .insert(format!("{to}{}", &path[from.len()..]), node);
            }
            let node = self.tree.remove(&from).unwrap();
            self.tree.insert(to, node);
            return Ok(reply);
        }
        let len = if matches!(request.op, OP_WRITE | OP_SYMLINK) {
            request.aux0 as usize
        } else {
            payload.len()
        };
        let path = self.find(&payload[..len], request.aux1)?;
        let node = self.tree.get(&path).cloned();
        match (request.op, node) {
            (OP_MKDIR | OP_CREATE, Some(_)) => return Err(STATUS_EEXIST),
            (OP_MKDIR, None) => drop(self.tree.insert(path, Node::Folder)),
            (OP_CREATE, None) => {
                assert_eq!(request.aux0, 0o200);
                self.tree.insert(path, Node::File(Vec::new(), false));
            }
            (OP_SYMLINK, None) if path.starts_with("/ntfs") => return Err(STATUS_EPERM),
            (OP_SYMLINK, None) => {
                let target = String::from_utf8(payload[len..].to_vec()).unwrap();
                self.tree.insert(path, Node::Link(target));
            }
            (_, None) => return Err(STATUS_ENOENT),
            (OP_STAT, Some(node)) => {
                (reply.arg1, reply.aux0) = match &node {
                    Node::Folder => (FLAG_IS_DIR, 0o040750),
                    Node::Link(_) => (FLAG_IS_SYMLINK, 0o120777),
                    Node::File(data, _) => {
                        reply.arg0 = data.len() as u64;
                        // The time of a file changes with its content.
                        reply.aux1 = data.iter().fold(1, |sum: u32, byte| {
                            sum.wrapping_mul(31).wrapping_add(u32::from(*byte))
                        });
                        (0, 0o100640)
                    }
                };
            }
            (OP_READDIR, Some(Node::Folder)) => {
                let start = path.len() + 1;
                let entries: Vec<VfsDirEntry> = below(&self.tree, &path)
                    .into_iter()
                    .filter(|path| !path[start..].contains('/'))
                    .map(|path| VfsDirEntry {
                        name: path[start..].into(),
                        is_dir: self.tree[path] == Node::Folder,
                        size: if let Node::File(data, _) = &self.tree[path] {
                            data.len() as u64
                        } else {
                            0
                        },
                    })
                    .collect();
                // The service sends every name. A small page makes a longer list need a second request.
                for (index, entry) in entries.iter().enumerate().skip(request.arg0 as usize) {
                    if reply.payload.len() + 12 + entry.name.len() > 300 {
                        reply.arg1 = index as u32;
                        break;
                    }
                    reply.payload.extend([u8::from(entry.is_dir), 0]);
                    reply
                        .payload
                        .extend((entry.name.len() as u16).to_le_bytes());
                    reply.payload.extend(entry.size.to_le_bytes());
                    reply.payload.extend(entry.name.as_bytes());
                }
            }
            (OP_READ, Some(Node::File(data, _))) => {
                // The disk returns a part of a long text.
                let part = if request.arg1 > 4096 { 9 } else { 4096 };
                reply.payload = data
                    .into_iter()
                    .skip(request.arg0 as usize)
                    .take(part)
                    .collect();
            }
            (OP_READLINK, Some(Node::Link(target))) => reply.payload = target.into_bytes(),
            (OP_CHMOD | OP_UTIMENS, Some(_)) => {}
            (OP_STATFS, Some(Node::Folder)) => {
                reply.payload = [0, 0, self.free.unwrap_or(1 << 30), 0, 0, 1]
                    .iter()
                    .flat_map(|number: &u64| number.to_le_bytes())
                    .collect();
            }
            (OP_WRITE, Some(Node::File(mut data, _))) => {
                // The disk takes a part of a long text.
                let part = &payload[len..payload.len().min(len + 20)];
                data.truncate(request.arg0 as usize);
                data.extend_from_slice(part);
                reply.arg0 = part.len() as u64;
                self.tree.insert(path, Node::File(data, false));
            }
            (OP_FSYNC, Some(node)) => {
                if let Node::File(data, _) = node {
                    self.tree.insert(path, Node::File(data, true));
                }
            }
            (OP_UNLINK, Some(Node::Folder)) => return Err(STATUS_EISDIR),
            (OP_UNLINK, Some(_)) => drop(self.tree.remove(&path)),
            (OP_RMDIR, Some(Node::Folder)) => {
                if !below(&self.tree, &path).is_empty() {
                    return Err(STATUS_ENOTEMPTY);
                }
                self.tree.remove(&path);
            }
            (OP_READDIR | OP_READ | OP_WRITE, Some(Node::Link(_))) => return Err(ELOOP),
            (op, Some(node)) => panic!("request {op} for {path}: {node:?}"),
        }
        Ok(reply)
    }
}

impl Storage for Fake {
    async fn call(&self, request: Request) -> Result<VfsMessage, Fault> {
        let mut state = self.state.lock().unwrap();
        assert!(state.requests < 5000, "the change does not end");
        let trouble = state
            .trouble
            .filter(|(at, _)| *at == state.requests)
            .map(|(_, trouble)| trouble);
        state.requests += 1;
        if state.lost {
            return Err(Fault::Lost);
        }
        state.broken |= trouble == Some(Trouble::Broken);
        if state.broken {
            return Err(Fault::Status(STATUS_EIO));
        }
        state.read_only |= trouble == Some(Trouble::ReadOnly);
        if state.read_only && request.write {
            return Err(Fault::Status(STATUS_EROFS));
        }
        if let Some(Trouble::Pull(vol)) = trouble {
            state.pulled = Some(vol);
        }
        if state.pulled == Some(request.vol.as_str()) {
            return Err(Fault::Refused(PULLED.into()));
        }
        let late = state.late.take();
        let answer = match trouble {
            Some(Trouble::Status(status)) => Err(Fault::Status(status)),
            Some(Trouble::LostBefore) => {
                state.lost = true;
                Err(Fault::Lost)
            }
            Some(Trouble::LostAfter) => {
                let _ = state.answer(&request);
                state.lost = true;
                Err(Fault::Lost)
            }
            Some(Trouble::Late) => {
                state.late = Some(request);
                Err(Fault::Lost)
            }
            Some(Trouble::Edit) => {
                // Nobody can guard the moment between the last look and the delete.
                let last = request.op == OP_UNLINK && request.payload == EDITED.as_bytes();
                if !last && let Some(file) = state.tree.get_mut(EDITED) {
                    *file = Node::File(b"edited".to_vec(), true);
                }
                state.answer(&request).map_err(Fault::Status)
            }
            Some(Trouble::Cancel) => {
                state.cancelled = true;
                state.answer(&request).map_err(Fault::Status)
            }
            Some(Trouble::Broken | Trouble::ReadOnly | Trouble::Pull(_)) | None => {
                state.answer(&request).map_err(Fault::Status)
            }
        };
        let tree = state.tree.clone();
        state.history.push(tree);
        state.finish(late);
        answer
    }

    fn volumes(&self) -> Vec<Volume> {
        self.volumes.clone()
    }

    async fn hiberfile(&self, vol: &str) -> Hiberfile {
        self.state.lock().unwrap().looks.push(vol.into());
        self.hiberfile.clone()
    }

    fn claims(&self) -> Vec<Claim> {
        self.claims.clone()
    }

    fn cancelled(&self) -> bool {
        self.state.lock().unwrap().cancelled
    }

    fn progress(&self, progress: Progress) {
        self.state.lock().unwrap().progress.push(progress);
    }
}

fn trash(fake: &Fake, paths: &[&str]) -> Change {
    let tree = fake.tree();
    Change::Trash {
        items: paths.iter().map(|path| seen(&tree, path)).collect(),
        date: DATE.into(),
    }
}

fn put_back(fake: &Fake, name: &str) -> Change {
    Change::PutBack {
        items: vec![seen(&fake.tree(), &format!("/vol0/.Trash-0/files/{name}"))],
    }
}

fn rename(fake: &Fake, path: &str, name: &str) -> Change {
    Change::Rename {
        item: seen(&fake.tree(), path),
        name: name.into(),
    }
}

fn new_folder(path: &str, name: Option<&str>) -> Change {
    Change::NewFolder {
        folder: place(path),
        name: name.map(Into::into),
    }
}

fn empty_trash(vol: &str) -> Change {
    Change::EmptyTrash { vol: vol.into() }
}

#[test]
fn a_new_folder_takes_the_next_free_name() {
    let fake = Fake::new(&[
        "/vol0/work/untitled folder/",
        "/vol0/work/untitled folder 2",
    ]);
    let done = fake.run(new_folder("vol0:/work", None)).unwrap();
    assert_eq!(done.places, [place("vol0:/work/untitled folder 3")]);
    assert_eq!(fake.tree()["/vol0/work/untitled folder 3"], Node::Folder);
    // A name from the person is no wish for another name.
    let error = fake
        .run(new_folder("vol0:/work", Some("untitled folder 2")))
        .unwrap_err();
    assert_eq!(error, "untitled folder 2: an item with this name exists");
}

#[test]
fn a_rename_never_replaces_an_item() {
    let fake = Fake::new(&["/vol0/work/a.txt", "/vol0/work/b.txt"]);
    let before = fake.tree();
    let error = fake
        .run(rename(&fake, "/vol0/work/a.txt", "b.txt"))
        .unwrap_err();
    assert_eq!(error, "The folder has another item with the name b.txt");
    assert_eq!(fake.tree(), before);
    fake.run(rename(&fake, "/vol0/work/a.txt", " c.txt "))
        .unwrap();
    assert_eq!(
        fake.paths(),
        ["/vol0/work", "/vol0/work/b.txt", "/vol0/work/c.txt"]
    );
    assert_eq!(fake.text("/vol0/work/c.txt"), "/vol0/work/a.txt");
}

#[test]
fn an_item_goes_to_the_trash_and_back() {
    let fake = Fake::new(&[
        "/vol0/my work/plan 100%.txt",
        "/vol0/my work/sub/deep/x",
        "/vol0/b",
    ]);
    let before = fake.tree();
    let done = fake
        .run(trash(
            &fake,
            &["/vol0/my work/plan 100%.txt", "/vol0/my work/sub"],
        ))
        .unwrap();
    assert_eq!(done.message, "Moved 2 items to the Trash");
    assert_eq!(
        fake.text("/vol0/.Trash-0/info/plan 100%.txt.trashinfo"),
        "[Trash Info]\nPath=my%20work/plan%20100%25.txt\nDeletionDate=2026-12-23T18:00:00\n"
    );
    assert_eq!(
        fake.text("/vol0/.Trash-0/files/sub/deep/x"),
        "/vol0/my work/sub/deep/x"
    );
    let back = fake.run(put_back(&fake, "plan 100%.txt")).unwrap();
    assert_eq!(back.message, "Put back vol0:/my work/plan 100%.txt");
    fake.run(put_back(&fake, "sub")).unwrap();
    let mut after = fake.tree();
    after.retain(|path, _| !path.contains("/.Trash-0"));
    assert_eq!(after, before);
    assert_eq!(
        below(&fake.tree(), "/vol0/.Trash-0/info"),
        Vec::<&String>::new()
    );
}

#[test]
fn two_items_with_one_name_keep_their_old_places() {
    let fake = Fake::new(&["/vol0/a/x.txt", "/vol0/b/x.txt"]);
    fake.run(trash(&fake, &["/vol0/a/x.txt"])).unwrap();
    fake.run(trash(&fake, &["/vol0/b/x.txt"])).unwrap();
    fake.run(put_back(&fake, "x 2.txt")).unwrap();
    assert_eq!(fake.text("/vol0/b/x.txt"), "/vol0/b/x.txt");
    // A new file took the old name. Both stay.
    add(&mut fake.state.lock().unwrap().tree, "/vol0/a/x.txt");
    assert_eq!(
        fake.run(put_back(&fake, "x.txt")).unwrap().places,
        [place("vol0:/a/x 2.txt")]
    );
    assert_eq!(
        fake.paths()
            .iter()
            .filter(|path| path.contains("x"))
            .count(),
        3
    );
}

#[test]
fn put_back_makes_a_missing_folder_and_stays_on_the_volume() {
    let fake = Fake::new(&["/vol0/a/b/x"]);
    fake.run(trash(&fake, &["/vol0/a/b/x"])).unwrap();
    fake.run(trash(&fake, &["/vol0/a"])).unwrap();
    fake.run(put_back(&fake, "x")).unwrap();
    assert_eq!(fake.text("/vol0/a/b/x"), "/vol0/a/b/x");

    for bad in [
        "Path=../../vol1/x",
        "Path=/etc/x",
        "Path=a/%2e%2e/%2e%2e/x",
        "Path=a//x",
        "Path=%zz",
        "Path=%",
        "Path=",
        "Nothing=x",
    ] {
        let fake = Fake::new(&["/vol0/.Trash-0/files/x"]);
        let text = format!("[Trash Info]\n{bad}\n").into_bytes();
        fake.state.lock().unwrap().tree.extend([
            ("/vol0/.Trash-0/info".into(), Node::Folder),
            (
                "/vol0/.Trash-0/info/x.trashinfo".into(),
                Node::File(text, true),
            ),
        ]);
        let error = fake.run(put_back(&fake, "x")).unwrap_err();
        assert_eq!(error, "CranOS does not know the old place of x", "{bad}");
    }
}

#[test]
fn the_trash_of_a_linux_desktop_works_too() {
    // An earlier system wrote these names. They have another order of lines and a text without an item.
    let fake = Fake::new(&[
        "/vol0/.Trash-0/files/old.txt",
        "/vol0/.Trash-0/info/gone.trashinfo",
        "/vol0/docs/",
    ]);
    let text = b"[Trash Info]\nDeletionDate=2020-01-01T00:00:00\nPath=docs/old.txt\n".to_vec();
    fake.state.lock().unwrap().tree.insert(
        "/vol0/.Trash-0/info/old.txt.trashinfo".into(),
        Node::File(text, true),
    );
    fake.run(put_back(&fake, "old.txt")).unwrap();
    assert_eq!(
        fake.text("/vol0/docs/old.txt"),
        "/vol0/.Trash-0/files/old.txt"
    );
    fake.run(empty_trash("vol0")).unwrap();
    assert_eq!(
        fake.paths(),
        [
            "/vol0/.Trash-0",
            "/vol0/.Trash-0/files",
            "/vol0/.Trash-0/info",
            "/vol0/docs",
            "/vol0/docs/old.txt"
        ]
    );
}

#[test]
fn an_empty_trash_deletes_links_and_not_their_targets() {
    let fake = Fake::new(&[
        "/vol0/keep/photo",
        "/vol0/t/a/b/c",
        "/vol0/t/a/d",
        "/vol0/t/e/f",
        "/vol0/t/g",
        "/vol0/t/way -> /vol0/keep",
        "/vol0/far -> /vol1",
        "/vol1/other",
    ]);
    fake.run(trash(&fake, &["/vol0/t", "/vol0/far"])).unwrap();
    assert_eq!(
        fake.run(empty_trash("vol0")).unwrap().message,
        "The Trash is empty"
    );
    assert_eq!(
        fake.paths(),
        [
            "/vol0/.Trash-0",
            "/vol0/.Trash-0/files",
            "/vol0/.Trash-0/info",
            "/vol0/keep",
            "/vol0/keep/photo",
            "/vol1/other"
        ]
    );
    // An empty Trash and a volume without a Trash are no errors.
    fake.run(empty_trash("vol0")).unwrap();
    fake.run(empty_trash("vol1")).unwrap();
}

#[test]
fn an_item_with_a_path_that_is_too_long_stays_complete() {
    let long = format!(
        "/vol0/.Trash-0/files/deep/{}/{}",
        "x".repeat(250),
        "y".repeat(250)
    );
    let fake = Fake::new(&[
        "/vol0/.Trash-0/files/deep/a",
        &long,
        "/vol0/.Trash-0/files/z",
    ]);
    let error = fake.run(empty_trash("vol0")).unwrap_err();
    assert!(
        error.contains("too long") && error.contains("1 of 2 items are deleted"),
        "{error}"
    );
    assert_eq!(
        fake.text("/vol0/.Trash-0/files/deep/a"),
        "/vol0/.Trash-0/files/deep/a"
    );
    assert!(!fake.tree().contains_key("/vol0/.Trash-0/files/z"));
}

#[test]
fn an_empty_trash_names_the_items_that_stay() {
    let files: Vec<String> = (0..5)
        .map(|i| format!("/vol0/.Trash-0/files/used {i}/x"))
        .collect();
    let mut paths: Vec<&str> = files.iter().map(String::as_str).collect();
    paths.push("/vol0/.Trash-0/files/free");
    let mut fake = Fake::new(&paths);
    for file in &files {
        fake = fake.claim(file, true);
    }
    let error = fake.run(empty_trash("vol0")).unwrap_err();
    for part in [
        "used 0 stays. Editor runs",
        "used 1 stays.",
        "used 2 stays.",
        "And 2 more.",
        "1 of 6 items are deleted",
    ] {
        assert!(error.contains(part), "{part}: {error}");
    }
    assert!(!error.contains("used 3"), "{error}");
    assert_eq!(
        files
            .iter()
            .filter(|file| fake.tree().contains_key(*file))
            .count(),
        5
    );
}

#[test]
fn a_disk_with_snapshots_keeps_its_trash() {
    let fake = Fake::new(&["/btrfs0/a/snapshot/x"]);
    fake.run(trash(&fake, &["/btrfs0/a"])).unwrap();
    let before = fake.tree();
    assert!(
        fake.run(empty_trash("btrfs0"))
            .unwrap_err()
            .contains("snapshot")
    );
    assert_eq!(fake.tree(), before);
}

#[test]
fn a_large_folder_leaves_the_trash() {
    let files: Vec<String> = (0..200)
        .map(|i| format!("/vol0/many/{}/file {i}", i % 7))
        .collect();
    let fake = Fake::new(&files.iter().map(String::as_str).collect::<Vec<_>>());
    fake.run(trash(&fake, &["/vol0/many"])).unwrap();
    fake.run(empty_trash("vol0")).unwrap();
    assert_eq!(
        fake.paths(),
        [
            "/vol0/.Trash-0",
            "/vol0/.Trash-0/files",
            "/vol0/.Trash-0/info"
        ]
    );
}

#[test]
fn a_change_does_not_go_through_a_link() {
    let fake = Fake::new(&[
        "/vol0/home/me/x",
        "/vol0/work/way -> /vol0/home/me",
        "/vol1/real/",
        "/vol1/.Trash-0 -> /vol0/home",
        "/vol1/y",
    ]);
    let before = fake.tree();
    for change in [
        trash(&fake, &["/vol0/work/way/x"]),
        rename(&fake, "/vol0/work/way/x", "z"),
        new_folder("vol0:/work/way", None),
        trash(&fake, &["/vol1/y"]),
        empty_trash("vol1"),
    ] {
        let error = fake.run(change.clone()).unwrap_err();
        assert!(error.contains("link"), "{change:?}: {error}");
        assert_eq!(fake.tree(), before, "{change:?}");
    }
}

fn copies(tree: &Tree, name: &str) -> Vec<String> {
    let holds = |node: &Node| matches!(node, Node::File(data, _) if data == name.as_bytes());
    tree.iter()
        .filter(|(_, node)| holds(node))
        .map(|(path, _)| path.clone())
        .collect()
}

fn after_power_loss(tree: &Tree) -> Tree {
    let cut = |node: &Node| match node {
        Node::File(_, false) => Node::File(Vec::new(), true),
        node => node.clone(),
    };
    tree.iter()
        .map(|(path, node)| (path.clone(), cut(node)))
        .collect()
}

#[test]
fn a_failure_at_any_request_loses_no_item() {
    let files = ["/vol0/work/a.txt", "/vol0/work/b/deep", "/vol0/c"];
    let changes: [&dyn Fn(&Fake) -> Change; 3] = [
        &|fake| trash(fake, &["/vol0/work/a.txt", "/vol0/work/b", "/vol0/c"]),
        &|fake| rename(fake, "/vol0/work/b", "new"),
        &|_| new_folder("vol0:/work", None),
    ];
    for change in changes {
        let clean = Fake::new(&files);
        clean.run(change(&clean)).unwrap();
        let requests = clean.state.lock().unwrap().requests;
        assert!(requests > 3);
        for at in 0..requests {
            for trouble in [
                Trouble::Status(STATUS_ENOSPC),
                Trouble::Status(STATUS_EROFS),
                Trouble::Status(STATUS_EIO),
                Trouble::LostBefore,
                Trouble::LostAfter,
                Trouble::Late,
                Trouble::Cancel,
            ] {
                let fake = Fake::new(&files).trouble(at, trouble);
                let result = fake.run(change(&fake));
                let context = format!("{trouble:?} at request {at}: {result:?}");
                for tree in fake
                    .state
                    .lock()
                    .unwrap()
                    .history
                    .iter()
                    .map(after_power_loss)
                {
                    for file in files {
                        let found = copies(&tree, file);
                        assert_eq!(found.len(), 1, "{context}: {file} is at {found:?}");
                        let Some(name) = found[0].strip_prefix("/vol0/.Trash-0/files/") else {
                            continue;
                        };
                        let name = name.split('/').next().unwrap();
                        let text = tree.get(&format!("/vol0/.Trash-0/info/{name}.trashinfo"));
                        let whole =
                            matches!(text, Some(Node::File(text, _)) if text.ends_with(b"\n"));
                        assert!(whole, "{context}: no old place for {name}: {text:?}");
                    }
                }
                let word = match trouble {
                    Trouble::Cancel => continue,
                    Trouble::Status(STATUS_EIO) => "reports an error",
                    Trouble::Status(_) => "the disk is",
                    _ => "stopped answering",
                };
                let error = result.expect_err(&context);
                assert!(error.contains(word), "{context}");
            }
        }
    }
}

#[test]
fn a_put_back_that_fails_keeps_the_item() {
    let make = || {
        let fake = Fake::new(&["/vol0/a/b/x"]);
        fake.run(trash(&fake, &["/vol0/a/b/x"])).unwrap();
        let mut tree = fake.tree();
        tree.remove("/vol0/a/b");
        *fake.state.lock().unwrap() = State {
            tree,
            ..Default::default()
        };
        fake
    };
    let clean = make();
    clean.run(put_back(&clean, "x")).unwrap();
    let requests = clean.state.lock().unwrap().requests;
    for at in 0..requests {
        for trouble in [
            Trouble::Status(STATUS_ENOSPC),
            Trouble::LostBefore,
            Trouble::LostAfter,
            Trouble::Late,
        ] {
            let fake = make().trouble(at, trouble);
            let _ = fake.run(put_back(&fake, "x"));
            for tree in fake
                .state
                .lock()
                .unwrap()
                .history
                .iter()
                .map(after_power_loss)
            {
                let found = copies(&tree, "/vol0/a/b/x");
                assert_eq!(found.len(), 1, "{trouble:?} at request {at}");
                if found[0].starts_with("/vol0/.Trash-0") {
                    assert!(
                        tree.contains_key("/vol0/.Trash-0/info/x.trashinfo"),
                        "{trouble:?} at request {at}"
                    );
                }
            }
        }
    }
}

#[test]
fn an_entry_that_stays_ends_the_work() {
    let make = || {
        Fake::new(&[
            "/vol0/.Trash-0/files/a/x",
            "/vol0/.Trash-0/files/a/y",
            "/vol0/.Trash-0/files/b",
            "/vol0/keep",
        ])
    };
    let clean = make();
    clean.run(empty_trash("vol0")).unwrap();
    let requests = clean.state.lock().unwrap().requests;
    let (mut refused, mut stopped) = (0, 0);
    for at in 0..requests {
        for trouble in [Trouble::Status(STATUS_EACCES), Trouble::Cancel] {
            let fake = make().trouble(at, trouble);
            let error = fake.run(empty_trash("vol0")).err().unwrap_or_default();
            refused += usize::from(error.contains("the disk refuses the change"));
            stopped += usize::from(error.starts_with("Stopped"));
            assert_eq!(fake.text("/vol0/keep"), "/vol0/keep");
        }
    }
    // Only the first look at the sizes of the work can pass without an error.
    assert_eq!(refused, requests);
    assert!(stopped > 5, "{stopped} of {requests}");
}

#[test]
fn a_changed_item_stays() {
    let fake = Fake::new(&["/vol0/x", "/vol0/d/"]);
    let change = |is_dir, size| Change::Trash {
        items: vec![Seen {
            place: place("vol0:/x"),
            is_dir,
            size,
        }],
        date: DATE.into(),
    };
    for change in [
        change(Some(true), None),
        change(Some(false), Some(1)),
        change(None, Some(1)),
    ] {
        assert_eq!(
            fake.run(change).unwrap_err(),
            "x changed. Open the folder again."
        );
    }
    fake.run(change(None, Some(7))).unwrap();
    assert_eq!(
        fake.run(change(None, None)).unwrap_err(),
        "x: it is not there any more"
    );
}

#[test]
fn an_installed_linux_keeps_its_files() {
    let fake = Fake::new(&[
        "/vol0/etc/os-release -> ../usr/lib/os-release",
        "/vol0/etc/hosts",
        "/vol0/usr/bin/sh",
        "/vol0/home/me/notes",
        "/vol0/srv/data",
        "/vol0/cranos/x",
        "/vol0/games/y",
        "/vol0/vmlinuz",
    ]);
    for path in [
        "/vol0/etc",
        "/vol0/etc/hosts",
        "/vol0/usr/bin/sh",
        "/vol0/vmlinuz",
        "/vol0/home",
        "/vol0/home/me",
    ] {
        let before = fake.tree();
        for change in [trash(&fake, &[path]), rename(&fake, path, "z")] {
            let error = fake.run(change).unwrap_err();
            assert!(error.contains("installed Linux"), "{path}: {error}");
        }
        assert_eq!(fake.tree(), before);
    }
    // Nothing takes the place of a system folder, and none gets a new entry.
    for change in [
        rename(&fake, "/vol0/games", "opt"),
        new_folder("vol0:/usr/bin", None),
        new_folder("vol0:/", Some("var")),
    ] {
        assert!(fake.run(change).unwrap_err().contains("installed Linux"));
    }
    for path in [
        "/vol0/home/me/notes",
        "/vol0/srv/data",
        "/vol0/cranos/x",
        "/vol0/games",
    ] {
        fake.run(trash(&fake, &[path])).unwrap();
    }
    fake.run(new_folder("vol0:/", Some("films"))).unwrap();
    // The same names are free on a disk without a system.
    let data = Fake::new(&["/vol0/etc/notes", "/vol0/usr/x"]);
    data.run(trash(&data, &["/vol0/etc", "/vol0/usr"])).unwrap();
}

#[test]
fn a_linux_in_subvolumes_keeps_its_files() {
    let arch = Fake::new(&[
        "/vol0/@/etc/fstab",
        "/vol0/@/usr/x",
        "/vol0/@log/y",
        "/vol0/@home/me/z",
    ]);
    let fedora = Fake::new(&[
        "/vol0/root/etc/os-release",
        "/vol0/root/usr/x",
        "/vol0/home/me/z",
    ]);
    for (fake, path) in [
        (&arch, "/vol0/@"),
        (&arch, "/vol0/@/usr/x"),
        (&arch, "/vol0/@log"),
        (&arch, "/vol0/@home"),
        (&arch, "/vol0/@home/me"),
        (&fedora, "/vol0/root"),
        (&fedora, "/vol0/root/usr"),
        (&fedora, "/vol0/home/me"),
    ] {
        assert!(
            fake.run(trash(fake, &[path]))
                .unwrap_err()
                .contains("installed Linux"),
            "{path}"
        );
    }
    arch.run(trash(&arch, &["/vol0/@home/me/z"])).unwrap();
    fedora.run(trash(&fedora, &["/vol0/home/me/z"])).unwrap();
}

#[test]
fn an_installed_windows_keeps_its_files() {
    let fake = Fake::new(&[
        "/ntfs0/WINDOWS/system32/x",
        "/ntfs0/Program Files/y",
        "/ntfs0/Users/Me/doc",
        "/ntfs0/Games/z",
        "/ntfs0/pagefile.sys",
    ]);
    for path in [
        "/ntfs0/WINDOWS",
        "/ntfs0/WINDOWS/system32/x",
        "/ntfs0/Program Files/y",
        "/ntfs0/Users",
        "/ntfs0/Users/Me",
    ] {
        assert!(
            fake.run(trash(&fake, &[path]))
                .unwrap_err()
                .contains("installed Windows"),
            "{path}"
        );
    }
    assert_eq!(
        fake.run(trash(&fake, &["/ntfs0/pagefile.sys"]))
            .unwrap_err(),
        "pagefile.sys belongs to the disk."
    );
    fake.run(trash(&fake, &["/ntfs0/Users/Me/doc"])).unwrap();
    fake.run(trash(&fake, &["/ntfs0/Games"])).unwrap();
}

#[test]
fn the_disk_and_its_trash_stay() {
    let fake = Fake::new(&["/vol0/.Trash-0/files/x", "/vol0/lost+found/", "/vol0/y"]);
    let root = Seen {
        place: Place::root("vol0"),
        is_dir: None,
        size: None,
    };
    let error = fake
        .run(Change::Trash {
            items: vec![root],
            date: DATE.into(),
        })
        .unwrap_err();
    assert_eq!(error, "vol0 is a whole disk.");
    for path in [
        "/vol0/.Trash-0",
        "/vol0/.Trash-0/files/x",
        "/vol0/lost+found",
    ] {
        fake.run(trash(&fake, &[path])).unwrap_err();
    }
    fake.run(rename(&fake, "/vol0/y", ".Trash-0")).unwrap_err();
    fake.run(new_folder("vol0:/.Trash-0/files", None))
        .unwrap_err();
    // Put Back takes only an item of the Trash.
    let error = fake
        .run(Change::PutBack {
            items: vec![seen(&fake.tree(), "/vol0/y")],
        })
        .unwrap_err();
    assert_eq!(error, "y is not an item of the Trash");
}

#[test]
fn a_program_keeps_its_image_and_its_home() {
    let files = [
        "/vol0/vm/app.img",
        "/vol0/cranos/homes/app/Downloads/f",
        "/vol0/shared/f",
        "/vol0/cranos/other",
    ];
    let stopped = Fake::new(&files)
        .claim("vol0:/vm/app.img", false)
        .claim("vol0:/shared", false)
        .claim("vol0:/cranos/homes/app", false);
    for path in ["/vol0/vm/app.img", "/vol0/vm", "/vol0/shared"] {
        for change in [trash(&stopped, &[path]), rename(&stopped, path, "z")] {
            assert!(
                stopped.run(change).unwrap_err().contains("Editor needs"),
                "{path}"
            );
        }
    }
    stopped
        .run(trash(
            &stopped,
            &["/vol0/cranos/homes/app/Downloads/f", "/vol0/cranos/other"],
        ))
        .unwrap();

    let running = Fake::new(&files).claim("vol0:/cranos/homes/app", true);
    for path in [
        "/vol0/cranos/homes/app/Downloads",
        "/vol0/cranos/homes/app/Downloads/f",
    ] {
        assert!(
            running
                .run(trash(&running, &[path]))
                .unwrap_err()
                .contains("Editor runs"),
            "{path}"
        );
    }
    // A new folder takes nothing away from the program.
    running
        .run(new_folder("vol0:/cranos/homes/app/Downloads", None))
        .unwrap();
    running
        .run(trash(&running, &["/vol0/cranos/other"]))
        .unwrap();
}

#[test]
fn a_file_stays_until_its_last_user_ends() {
    let files = [
        "/vol0/work/plan/a.txt",
        "/vol0/work/plan 2/a.txt",
        "/vol0/work/planning/b",
    ];
    let mut fake = Fake::new(&files);
    // A window of a Linux guest and a Windows guest have the same file open.
    for label in ["Editor", "Windows"] {
        fake.claims.push(Claim {
            place: place("vol0:/work/plan/a.txt"),
            label: label.into(),
            running: true,
        });
    }
    while let Some(claim) = fake.claims.first().cloned() {
        for path in ["/vol0/work/plan/a.txt", "/vol0/work/plan", "/vol0/work"] {
            for change in [trash(&fake, &[path]), rename(&fake, path, "z")] {
                assert!(
                    fake.run(change)
                        .unwrap_err()
                        .starts_with(&format!("{} runs", claim.label)),
                    "{path}"
                );
            }
        }
        fake.claims.remove(0);
        // The neighbors have names that start with the same letters.
        let free = ["/vol0/work/plan 2", "/vol0/work/planning"][fake.claims.len()];
        fake.run(trash(&fake, &[free])).unwrap();
    }
    fake.run(rename(&fake, "/vol0/work/plan", "z")).unwrap();
}

#[test]
fn a_program_names_its_image_its_home_and_its_mounts() {
    let of = |image: &str, folders: &[&str]| {
        let claims = rules::needs(
            "Editor",
            true,
            image,
            folders.iter().copied(),
            &["vol0", "ntfs2"],
        );
        assert!(
            claims
                .iter()
                .all(|claim| claim.running && claim.label == "Editor")
        );
        claims
            .iter()
            .map(|claim| claim.place.shown())
            .collect::<Vec<_>>()
    };
    let both = [
        "vol0:/cranos/app.img",
        "vol0:/cranos/images/app.img",
        "/ntfs2/cranos/app.img",
        "/ntfs2/cranos/images/app.img",
    ];
    assert_eq!(of("app", &[]), both);
    assert_eq!(of("app.img", &[]), both);
    assert_eq!(
        of(
            "vol0:/cranos/win11.img",
            &["/ntfs2/cranos/homes/app", "not a path"]
        ),
        ["/ntfs2/cranos/homes/app", "vol0:/cranos/win11.img"]
    );
    assert!(of("", &[]).is_empty());
}

#[test]
fn a_running_program_does_not_stop_a_new_file() {
    let mut fake = Fake::new(&["/vol0/work/a.txt", "/vol0/other/b"]);
    fake.run(trash(&fake, &["/vol0/work/a.txt"])).unwrap();
    fake.claims.push(Claim {
        place: place("/vol0/work"),
        label: "Editor".into(),
        running: true,
    });
    fake.run(Change::NewFolder {
        folder: place("/vol0/work"),
        name: None,
    })
    .unwrap();
    fake.run(Change::PutBack {
        items: vec![seen(&fake.tree(), "/vol0/.Trash-0/files/a.txt")],
    })
    .unwrap();
    let paths = fake.paths();
    assert!(
        ["/vol0/work/a.txt", "/vol0/work/untitled folder"]
            .iter()
            .all(|path| paths.iter().any(|known| known == path)),
        "{paths:?}"
    );
    fake.run(trash(&fake, &["/vol0/work/a.txt"])).unwrap_err();
}

#[test]
fn the_api_asks_for_the_same_changes() {
    let ask = |op: &str, paths: &[&str], name: Option<&str>, confirm| {
        Ask {
            op: op.into(),
            paths: paths.iter().map(|path| path.to_string()).collect(),
            name: name.map(String::from),
            confirm,
            ..Ask::default()
        }
        .change("2026-12-23T18:00:00".into())
    };
    let seen = |path: &str| Seen {
        place: place(path),
        is_dir: None,
        size: None,
    };
    assert_eq!(
        ask("new_folder", &["vol0:/a"], None, false),
        Ok(Change::NewFolder {
            folder: place("/vol0/a"),
            name: None
        })
    );
    assert_eq!(
        ask("rename", &["vol0:/a"], Some("b"), false),
        Ok(Change::Rename {
            item: seen("/vol0/a"),
            name: "b".into()
        })
    );
    let trashed = Change::Trash {
        items: vec![seen("/vol0/a"), seen("/vol0/b")],
        date: "2026-12-23T18:00:00".into(),
    };
    assert_eq!(
        ask("trash", &["vol0:/a", "/vol0/b"], None, false),
        Ok(trashed)
    );
    assert!(
        ask("empty_trash", &["vol0:/"], None, false)
            .unwrap_err()
            .contains("confirm")
    );
    assert_eq!(
        ask("empty_trash", &["vol0:/"], None, true),
        Ok(Change::EmptyTrash { vol: "vol0".into() })
    );
    for (op, paths, name) in [
        ("rename", &["vol0:/a"][..], None),
        ("rename", &[], Some("b")),
        ("trash", &[], None),
        ("trash", &["../a"], None),
        ("erase", &["vol0:/a"], None),
    ] {
        assert!(ask(op, paths, name, true).is_err(), "{op} {paths:?}");
    }
}

#[test]
fn the_folders_of_the_programs_stay() {
    let fake = Fake::new(&[
        "/vol0/cranos/homes/a.img",
        "/vol0/cranos/homes/old/a.img",
        "/vol0/cranos/images/b.IMG",
        "/vol0/cranos/snapshots.img",
        "/vol0/cranos/homes.txt",
        "/vol0/cranos/images/notes",
        "/vol0/data/cranos/homes/x",
    ]);
    let before = fake.tree();
    for path in [
        "/vol0/cranos",
        "/vol0/cranos/homes",
        "/vol0/cranos/images",
        "/vol0/cranos/snapshots.img",
        "/vol0/cranos/homes/a.img",
        "/vol0/cranos/homes/old",
        "/vol0/cranos/images/b.IMG",
    ] {
        for change in [
            trash(&fake, &["/vol0/cranos/homes.txt", path]),
            rename(&fake, path, "z"),
        ] {
            assert_eq!(
                fake.run(change).unwrap_err(),
                "CranOS keeps its programs here.",
                "{path}"
            );
        }
    }
    // A new folder there would count as the home of a program.
    assert_eq!(
        fake.run(new_folder("vol0:/cranos/homes", None))
            .unwrap_err(),
        "CranOS keeps its programs here."
    );
    assert_eq!(fake.tree(), before);
    let free = [
        "/vol0/cranos/homes/old/a.img",
        "/vol0/cranos/homes.txt",
        "/vol0/cranos/images/notes",
        "/vol0/data/cranos/homes",
    ];
    fake.run(trash(&fake, &free)).unwrap();
}

#[test]
fn an_empty_trash_keeps_programs_from_another_desktop() {
    for (old, item) in [
        ("cranos", "homes/app/f"),
        ("cranos", "snapshots.img"),
        ("cranos/homes", "app/f"),
        ("cranos/images", "b/c.img b.img"),
    ] {
        let files: Vec<String> = item
            .split(' ')
            .map(|file| format!("/vol0/.Trash-0/files/thing/{file}"))
            .collect();
        let mut paths: Vec<&str> = files.iter().map(String::as_str).collect();
        paths.push("/vol0/.Trash-0/files/a.txt");
        let fake = Fake::new(&paths);
        let text = format!("[Trash Info]\nPath={old}\n").into_bytes();
        fake.state.lock().unwrap().tree.extend([
            ("/vol0/.Trash-0/info".into(), Node::Folder),
            (
                "/vol0/.Trash-0/info/thing.trashinfo".into(),
                Node::File(text, true),
            ),
        ]);
        let error = fake.run(empty_trash("vol0")).unwrap_err();
        assert_eq!(
            error,
            "thing stays. It holds programs of CranOS. Put it back. (1 of 2 items are deleted)",
            "{old}/{item}"
        );
        assert!(!fake.tree().contains_key("/vol0/.Trash-0/files/a.txt"));
        fake.run(put_back(&fake, "thing")).unwrap();
        for file in &files {
            assert_eq!(fake.text(&file.replace(".Trash-0/files/thing", old)), *file);
        }
        fake.run(empty_trash("vol0")).unwrap();
    }
}

#[test]
fn each_home_has_one_row_of_downloads() {
    let program = |label: &str, home: Home| Program {
        label: label.into(),
        home,
    };
    let folder = |path: &str| Home::Folder(path.into());
    let rows = downloads::rows(&[
        program("Editor", folder("/ntfs2/cranos/homes/shared")),
        program("Browser", folder("vol0:/cranos/homes/browser")),
        program("Painter", folder("/ntfs2/cranos/homes/shared/")),
        program("Editor", folder("/ntfs2/cranos/homes/shared")),
        program("Player", Home::Volume("player.img".into())),
    ]);
    let shown: Vec<_> = rows
        .iter()
        .map(|row| (row.label.as_str(), &row.target))
        .collect();
    assert_eq!(
        shown[0],
        (
            "Editor +1",
            &Target::Folder(place("/ntfs2/cranos/homes/shared"))
        )
    );
    assert_eq!(
        shown[1],
        (
            "Browser",
            &Target::Folder(place("/vol0/cranos/homes/browser"))
        )
    );
    assert_eq!(shown[2].0, "Player");
    assert!(
        matches!(shown[2].1, Target::Hidden(why) if why.contains("Player") && why.contains("Open the program"))
    );
    assert_eq!(shown.len(), 3);
}

#[test]
fn clicks_with_keys_select_several_rows() {
    let rows = ["a", "b", "c", "d", "e"];
    let mut picked = Selection::default();
    let mut pick = |name: &str, how| {
        picked.pick(&rows, name, how);
        picked.clone()
    };
    assert_eq!(pick("b", Pick::One).names(), ["b"]);
    assert_eq!(pick("d", Pick::Range).names(), ["b", "c", "d"]);
    assert_eq!(pick("a", Pick::Range).names(), ["a", "b"]);
    assert_eq!(pick("e", Pick::Toggle).names(), ["a", "b", "e"]);
    assert_eq!(pick("a", Pick::Toggle).names(), ["b", "e"]);
    assert_eq!(pick("c", Pick::One).names(), ["c"]);
    // Shift and an arrow make the range longer and shorter.
    assert_eq!(picked.step(&rows, true, Pick::Range), Some(3));
    assert_eq!(picked.step(&rows, true, Pick::Range), Some(4));
    assert_eq!(picked.names(), ["c", "d", "e"]);
    assert_eq!(picked.step(&rows, false, Pick::Range), Some(3));
    assert_eq!(picked.names(), ["c", "d"]);
    assert_eq!(picked.step(&rows, false, Pick::One), Some(2));
    assert_eq!(picked.names(), ["c"]);
    // A range without a start is a click. A new list forgets the rows that are gone.
    let mut late = Selection::default();
    late.pick(&rows, "d", Pick::Range);
    assert_eq!(late.names(), ["d"]);
    late.pick(&rows, "b", Pick::Toggle);
    late.keep(&["a", "b"]);
    assert_eq!(
        (late.names(), late.lead()),
        (&["b".to_string()][..], Some("b"))
    );
    assert_eq!(Selection::default().step(&[], true, Pick::One), None);
    assert_eq!(Selection::default().step(&rows, false, Pick::One), Some(4));
}

fn with_hiberfile(name: &str, start: &[u8], len: usize) -> Fake {
    let fake = Fake::new(&["/ntfs0/x", "/ntfs1/y", "/vol0/z"]);
    let mut page = vec![0; len];
    page[..start.len()].copy_from_slice(start);
    fake.state
        .lock()
        .unwrap()
        .tree
        .insert(format!("/ntfs1/{name}"), Node::File(page, true));
    fake
}

#[test]
fn a_windows_that_sleeps_closes_every_disk_of_windows() {
    let page = HIBERFILE_BYTES;
    for (name, start, len, sleeps) in [
        ("hiberfil.sys", &b"hibr"[..], page * 2, true),
        ("HIBERFIL.SYS", b"HIBR", page * 2, true),
        ("hiberfil.sys", b"RSTR", page * 2, true),
        ("hiberfil.sys", b"", 100, true),
        ("hiberfil.sys", b"wake", page * 2, false),
        ("hiberfil.sys", b"WAKE", page * 2, false),
        ("hiberfil.sys", b"", page * 2, false),
        ("hiberfil.txt", b"hibr", page * 2, false),
    ] {
        let context = format!("{name} {start:?} {len}");
        let fake = with_hiberfile(name, start, len);
        let before = fake.tree();
        for change in [
            trash(&fake, &["/ntfs0/x"]),
            rename(&fake, "/ntfs1/y", "w"),
            new_folder("/ntfs0", None),
            empty_trash("ntfs0"),
        ] {
            let result = fake.run(change);
            assert_eq!(
                result.as_ref().err().map(String::as_str),
                sleeps.then_some(WINDOWS_SLEEPS),
                "{context}"
            );
            if sleeps {
                assert_eq!(fake.tree(), before, "{context}");
            }
        }
        fake.run(trash(&fake, &["/vol0/z"])).unwrap();
    }
    assert!(
        windows_sleeps(4096, b"wake"),
        "a short answer of the disk proves nothing"
    );
}

#[test]
fn a_disk_of_windows_without_a_mount_counts_too() {
    let sleeping = Hiberfile::Found(8192, [&b"hibr"[..], &[0; 4092]].concat());
    let awake = Hiberfile::Found(8192, vec![0; 4096]);
    for (hiberfile, error) in [
        (sleeping, Some(WINDOWS_SLEEPS)),
        (awake, None),
        (Hiberfile::Missing, None),
        (
            Hiberfile::Unknown,
            Some(
                "CranOS cannot read the disk ntfs1, so it cannot see whether Windows is shut down.",
            ),
        ),
    ] {
        let mut fake = Fake::new(&["/ntfs0/x"]);
        fake.volumes[3] = Volume {
            mounted: false,
            access: Access::Closed("no"),
            ..volume("ntfs1", FsKind::Ntfs)
        };
        fake.hiberfile = hiberfile;
        assert_eq!(
            fake.run(trash(&fake, &["/ntfs0/x"])).err().as_deref(),
            error
        );
        assert_eq!(fake.run(new_folder("/ntfs1", None)).unwrap_err(), "no");
        let looks = core::mem::take(&mut fake.state.lock().unwrap().looks);
        assert!(
            !looks.is_empty() && looks.iter().all(|vol| vol == "ntfs1"),
            "{looks:?}"
        );
        // Windows does not read ext4, so a change there does not wait for the disk of Windows.
        fake.run(new_folder("/vol0", None)).unwrap();
        assert_eq!(fake.state.lock().unwrap().looks, Vec::<String>::new());
    }
}

#[test]
fn a_disk_that_is_only_readable_can_be_a_source() {
    // A copy changes nothing on its source, so a Linux that sleeps does not close it.
    let open = Partition {
        fs: FsKind::Ext4,
        boot: false,
        owner: "storage_service",
        rw: false,
        writable_disk: false,
        service_runs: true,
        service_can_run: true,
        service_keeps_inside: true,
        closed: Some(ASLEEP),
        windows: None,
    };
    let stopped = Partition {
        service_runs: false,
        ..open
    };
    assert_eq!(rules::closed_source(open, true), None);
    assert_eq!(rules::closed_source(stopped, false), None);
    for (part, mounted, word) in [
        (Partition { boot: true, ..open }, true, "starts CranOS"),
        (open, false, "did not open"),
        (
            Partition {
                service_can_run: false,
                ..stopped
            },
            false,
            "virtualization",
        ),
    ] {
        assert!(rules::closed_source(part, mounted).unwrap().contains(word));
    }
}

#[test]
fn each_closed_disk_says_why() {
    let open = Partition {
        fs: FsKind::Ext4,
        boot: false,
        owner: "storage_service",
        rw: true,
        writable_disk: true,
        service_runs: true,
        service_can_run: true,
        service_keeps_inside: true,
        closed: None,
        windows: None,
    };
    assert_eq!(access(open), Access::Write);
    assert_eq!(
        access(Partition {
            fs: FsKind::Exfat,
            ..open
        }),
        Access::Write
    );
    assert_eq!(
        access(Partition {
            owner: "host_ro",
            service_runs: false,
            ..open
        }),
        Access::Later
    );
    for (part, word) in [
        (
            Partition {
                boot: true,
                fs: FsKind::Vfat,
                ..open
            },
            "starts from",
        ),
        (
            Partition {
                fs: FsKind::Iso9660,
                ..open
            },
            "disc image",
        ),
        (
            Partition {
                fs: FsKind::Ntfs,
                ..open
            },
            "with NTFS yet",
        ),
        (
            Partition {
                fs: FsKind::Unknown,
                ..open
            },
            "this kind of disk",
        ),
        (
            Partition {
                writable_disk: false,
                ..open
            },
            "USB and SATA",
        ),
        (
            Partition {
                service_keeps_inside: false,
                ..open
            },
            "older than CranOS",
        ),
        (Partition { rw: false, ..open }, "needs a check"),
        (
            Partition {
                rw: false,
                closed: Some(ASLEEP),
                ..open
            },
            "Linux is asleep",
        ),
        (
            Partition {
                rw: false,
                closed: Closed::Unknown(1).why(),
                ..open
            },
            "gave no answer yet",
        ),
        (
            Partition {
                fs: FsKind::Exfat,
                rw: false,
                windows: Some(WINDOWS_SLEEPS),
                ..open
            },
            "Windows is not fully shut down",
        ),
        (
            Partition {
                owner: "legacy_cranvol",
                ..open
            },
            "as its home",
        ),
        (
            Partition {
                owner: "unmounting",
                ..open
            },
            "ejected",
        ),
        (
            Partition {
                owner: "host_ro",
                ..open
            },
            "did not open",
        ),
        (
            Partition {
                owner: "host_ro",
                service_runs: false,
                service_can_run: false,
                ..open
            },
            "virtualization",
        ),
    ] {
        assert!(
            matches!(access(part), Access::Closed(why) if why.contains(word)),
            "{part:?}: {:?}",
            access(part)
        );
    }
    for kind in [
        FsKind::Ext4,
        FsKind::Ntfs,
        FsKind::Btrfs,
        FsKind::Xfs,
        FsKind::Exfat,
        FsKind::Vfat,
        FsKind::F2fs,
        FsKind::Iso9660,
    ] {
        assert_eq!(rules::kind_of(kind.label()), kind);
    }
    assert_eq!(rules::kind_of("zfs"), FsKind::Unknown);
    for (vol, word) in [
        ("ram", "memory"),
        ("data0", "own data"),
        ("esp0", "starts from"),
    ] {
        assert!(rules::closed_place(vol).contains(word));
        assert!(
            Fake::new(&[])
                .run(empty_trash(vol))
                .unwrap_err()
                .contains(word)
        );
    }
}

#[test]
fn a_path_names_one_entry() {
    for (shown, vol, path) in [
        ("vol0:/", "vol0", "/"),
        ("vol0:/a:b/c", "vol0", "/a:b/c"),
        ("/vol0/a", "vol0", "/a"),
        ("/ntfs2/x:y", "ntfs2", "/x:y"),
        ("/ntfs2/", "ntfs2", "/"),
        ("/exfat0/A b", "exfat0", "/A b"),
    ] {
        let place = Place::parse(shown).unwrap();
        assert_eq!((place.vol(), place.path()), (vol, path), "{shown}");
        assert_eq!(Place::parse(&place.shown()).unwrap(), place);
    }
    let long = format!("vol0:/{}", "x/".repeat(300));
    for bad in [
        "",
        "home",
        "vol0:",
        "/ram/x",
        "/esp0/EFI",
        "/data0/x",
        "vol0:/a/../b",
        "vol0:/a/./b",
        "vol0:/a\\b",
        "vol0:/name ",
        "vol0:/WIFI.KEY",
        &long,
    ] {
        assert!(Place::parse(bad).is_err(), "{bad}");
    }
    for (shown, word) in [
        ("/ram/x", "memory"),
        ("/esp0/EFI", "starts from"),
        ("/data0/x", "its own data"),
    ] {
        assert!(Place::parse(shown).unwrap_err().contains(word), "{shown}");
    }
    assert!(place("vol0:/a").holds(&place("vol0:/A/b")));
    assert!(!place("vol0:/a").holds(&place("vol0:/ab")));
    assert!(!place("vol0:/a").holds(&place("vol1:/a/b")));
    assert_eq!(place("vol0:/a").parent(), place("vol0:/"));
    assert_eq!(place("vol0:/a/b").parent(), place("vol0:/a"));
}

#[test]
fn a_name_fits_the_disk() {
    for name in ["a", ".config", "a b", "Ünï", "a:b", "what?", "con", "x."] {
        assert_eq!(names::check(name, false), Ok(name));
    }
    for name in ["", " ", ".", "..", "a/b", "a\\b", "a\nb", &"x".repeat(256)] {
        assert!(names::check(name, false).is_err(), "{name}");
    }
    for name in ["a:b", "what?", "con", "NUL.txt", "com1", "lpt9.x", "x."] {
        assert!(names::check(name, true).is_err(), "{name}");
    }
    for name in ["console", "com", "com10", "nul2", "a.b"] {
        assert_eq!(names::check(name, true), Ok(name));
    }
    assert_eq!(names::numbered("report.pdf", 1), "report.pdf");
    assert_eq!(names::numbered("report.pdf", 2), "report 2.pdf");
    assert_eq!(names::numbered(".config", 2), ".config 2");
    assert_eq!(names::numbered("v1.2 final", 2), "v1.2 final 2");
    let long = names::numbered(&format!("{}.txt", "é".repeat(125)), 12);
    assert!(long.len() <= 255 && long.ends_with("é 12.txt"), "{long}");
}

#[test]
fn a_long_name_fits_into_the_trash() {
    let path = format!("/vol0/{}.txt", "x".repeat(251));
    let fake = Fake::new(&[&path]);
    fake.run(trash(&fake, &[&path])).unwrap();
    let paths = fake.paths();
    assert!(
        paths
            .iter()
            .all(|path| path.rsplit('/').next().unwrap().len() <= 255)
    );
    let name = paths
        .iter()
        .find_map(|path| path.strip_prefix("/vol0/.Trash-0/files/"))
        .unwrap();
    fake.run(put_back(&fake, name)).unwrap();
    assert_eq!(fake.text(&path), path);
}

#[test]
fn typing_replaces_the_name_and_keeps_the_extension() {
    let typed = |name: &str, is_dir: bool, keys: &[EditKey]| {
        let (mut text, mut edit) = (String::from(name), names::selected(name, is_dir));
        for key in keys {
            edit.key(
                &mut text,
                *key,
                false,
                false,
                Rules {
                    lines: 1,
                    max: 255,
                    secret: false,
                },
            );
        }
        text
    };
    let new = ['p', 'l', 'a', 'n'].map(EditKey::Char);
    assert_eq!(typed("report.pdf", false, &new), "plan.pdf");
    assert_eq!(typed("v1.2", true, &new), "plan");
    assert_eq!(typed(".profile", false, &new), "plan");
    assert_eq!(
        typed(
            "\u{444}\u{430}\u{439}\u{43b}.txt",
            false,
            &[EditKey::Left, EditKey::Char('z')]
        ),
        "z\u{444}\u{430}\u{439}\u{43b}.txt"
    );
    assert_eq!(
        typed("ab.c", false, &[EditKey::Right, EditKey::Char('z')]),
        "abz.c"
    );
}

fn transfer(fake: &Fake, way: Way, paths: &[&str], to: &str, clash: Option<Clash>) -> Change {
    let tree = fake.tree();
    Change::Transfer {
        items: paths.iter().map(|path| seen(&tree, path)).collect(),
        to: place(to),
        way,
        clash,
        date: DATE.into(),
    }
}

#[test]
fn a_move_deletes_no_folder_that_can_hold_a_snapshot() {
    let fake = Fake::new(&[
        "/btrfs0/a/snapshot/x",
        "/btrfs0/part/b/y",
        "/btrfs0/part/z",
        "/btrfs0/w",
        "/vol0/part/c/v",
        "/vol0/keep",
    ]);
    let before = fake.tree();
    for (path, to) in [("/btrfs0/a", "/vol0"), ("/btrfs0/part/b", "/btrfs0")] {
        let error = fake
            .run(transfer(&fake, Way::Move, &[path], to, None))
            .unwrap_err();
        assert!(error.contains("Copy it instead"), "{path}: {error}");
        assert_eq!(fake.tree(), before, "{path}");
    }
    // Files and the folders of other disks still move.
    for (path, to) in [
        ("/btrfs0/w", "/vol0"),
        ("/btrfs0/part/z", "/btrfs0"),
        ("/vol0/part/c", "/vol0"),
    ] {
        fake.run(transfer(&fake, Way::Move, &[path], to, None))
            .unwrap();
        assert!(!fake.tree().contains_key(path), "{path}");
    }
    assert!(
        fake.tree().contains_key("/vol0/c/v")
            && fake.tree().contains_key("/btrfs0/z")
            && fake.tree().contains_key("/vol0/w")
    );
}

fn inside(tree: &Tree, folder: &str) -> Vec<(String, Node)> {
    below(tree, folder)
        .into_iter()
        .map(|path| (path[folder.len()..].into(), tree[path].clone()))
        .collect()
}

const FROM: [&str; 5] = [
    "/vol0/from/a long name of a file.txt",
    "/vol0/from/b/deep",
    "/vol0/from/b/empty/",
    "/vol0/from/link -> /vol0/outside",
    "/vol0/outside/keep",
];

#[test]
fn a_copy_and_a_move_take_the_whole_folder() {
    for (way, to) in [
        (Way::Copy, "vol0:/"),
        (Way::Copy, "vol1:/new"),
        (Way::Move, "vol1:/new"),
        (Way::Move, "vol0:/new"),
    ] {
        let fake = Fake::new(&[&FROM[..], &["/vol0/new/", "/vol1/new/"]].concat());
        let before = fake.tree();
        let done = fake
            .run(transfer(&fake, way, &["/vol0/from"], to, None))
            .unwrap();
        let name = if to == "vol0:/" { "from 2" } else { "from" };
        assert_eq!(done.places, [place(to).child(name)], "{way:?} to {to}");
        let (after, end) = (
            after_power_loss(&fake.tree()),
            format!("/{}{}", done.places[0].vol(), done.places[0].path()),
        );
        assert_eq!(
            inside(&after, &end),
            inside(&before, "/vol0/from"),
            "{way:?} to {to}"
        );
        let source = inside(&after, "/vol0/from");
        assert_eq!(
            source,
            if way == Way::Copy {
                inside(&before, "/vol0/from")
            } else {
                Vec::new()
            }
        );
        assert_eq!(after.contains_key("/vol0/from"), way == Way::Copy);
        assert_eq!(after["/vol0/outside/keep"], before["/vol0/outside/keep"]);
        let state = fake.state.lock().unwrap();
        if let Some(last) = state.progress.last() {
            assert_eq!(
                (last.bytes, last.all),
                (last.all, FROM[0].len() as u64 + FROM[1].len() as u64),
                "{way:?} to {to}"
            );
        } else {
            assert_eq!((way, to), (Way::Move, "vol0:/new"));
        }
    }
}

#[test]
fn a_taken_name_is_a_question() {
    let files = [
        "/vol0/a/x.txt",
        "/vol0/a/y.txt",
        "/vol0/b/x.txt",
        "/vol1/b/x.txt",
    ];
    for way in [Way::Copy, Way::Move] {
        for to in ["/vol0/b", "/vol1/b"] {
            let make = || Fake::new(&files);
            let both = ["/vol0/a/x.txt", "/vol0/a/y.txt"];
            let fake = make();
            let done = fake.run(transfer(&fake, way, &both, to, None)).unwrap();
            assert_eq!(done.asks, ["x.txt"]);
            assert_eq!(done.message, "b has an item with the name x.txt already");
            assert_eq!(fake.tree(), make().tree());

            let fake = make();
            let done = fake
                .run(transfer(&fake, way, &both, to, Some(Clash::KeepBoth)))
                .unwrap();
            assert_eq!(
                done.places,
                [place(to).child("x 2.txt"), place(to).child("y.txt")]
            );
            assert_eq!(fake.text(&format!("{to}/x.txt")), format!("{to}/x.txt"));
            assert_eq!(fake.text(&format!("{to}/x 2.txt")), "/vol0/a/x.txt");

            let fake = make();
            let done = fake
                .run(transfer(&fake, way, &both, to, Some(Clash::Replace)))
                .unwrap();
            assert_eq!(
                done.places,
                [place(to).child("x.txt"), place(to).child("y.txt")]
            );
            assert_eq!(fake.text(&format!("{to}/x.txt")), "/vol0/a/x.txt");
            let vol = &to[..5];
            assert_eq!(
                fake.text(&format!("{vol}/.Trash-0/files/x.txt")),
                format!("{to}/x.txt")
            );
            fake.run(Change::PutBack {
                items: vec![seen(&fake.tree(), &format!("{vol}/.Trash-0/files/x.txt"))],
            })
            .unwrap();
            assert_eq!(fake.text(&format!("{to}/x 2.txt")), format!("{to}/x.txt"));

            let fake = make();
            let done = fake
                .run(transfer(&fake, way, &both, to, Some(Clash::Skip)))
                .unwrap();
            assert_eq!(done.places, [place(to).child("y.txt")]);
            assert!(
                done.message.ends_with("Left out 1 item"),
                "{}",
                done.message
            );
            assert_eq!(fake.text(&format!("{to}/x.txt")), format!("{to}/x.txt"));
            assert_eq!(fake.text("/vol0/a/x.txt"), "/vol0/a/x.txt");
        }
    }
}

#[test]
fn a_failure_at_any_request_of_a_transfer_loses_nothing() {
    let old = "/vol1/to/from/old";
    let files = [&FROM[..], &[old]].concat();
    let contents = [FROM[0], FROM[1], FROM[4], old];
    const ENDS: [(&str, &str, &str, &str); 4] = [
        (
            "/vol1/to/from",
            "/vol1/to/from/",
            "/vol1/to/from/old",
            "/vol1/to/from/b/deep",
        ),
        (
            "/vol1/to/from 2",
            "/vol1/to/from 2/",
            "/vol1/to/from 2/old",
            "/vol1/to/from 2/b/deep",
        ),
        (
            "/vol0/from 2",
            "/vol0/from 2/",
            "/vol0/from 2/old",
            "/vol0/from 2/b/deep",
        ),
        (
            "/vol0/outside/from",
            "/vol0/outside/from/",
            "/vol0/outside/from/old",
            "/vol0/outside/from/b/deep",
        ),
    ];
    let before_from = inside(&Fake::new(&files).tree(), "/vol0/from");
    let before_from_names: Vec<&str> = before_from.iter().map(|(name, _)| name.as_str()).collect();
    let has_synced_content = |tree: &Tree, content: &[u8]| {
        tree.values()
            .any(|node| matches!(node, Node::File(data, true) if data == content))
    };
    let mut rests = 0;
    for (way, to) in [
        (Way::Copy, "/vol1/to"),
        (Way::Move, "/vol1/to"),
        (Way::Copy, "/vol0"),
        (Way::Move, "/vol0/outside"),
    ] {
        for clash in [Clash::Replace, Clash::KeepBoth] {
            let clean = Fake::new(&files);
            clean
                .run(transfer(&clean, way, &["/vol0/from"], to, Some(clash)))
                .unwrap();
            let requests = clean.state.lock().unwrap().requests;
            for at in 0..requests {
                for trouble in [
                    Trouble::Status(STATUS_ENOSPC),
                    Trouble::Status(STATUS_EIO),
                    Trouble::LostBefore,
                    Trouble::LostAfter,
                    Trouble::Late,
                    Trouble::Cancel,
                    Trouble::Broken,
                    Trouble::ReadOnly,
                    Trouble::Pull("vol0"),
                    Trouble::Pull("vol1"),
                    Trouble::Edit,
                ] {
                    let fake = Fake::new(&files).trouble(at, trouble);
                    let result = fake.run(transfer(&fake, way, &["/vol0/from"], to, Some(clash)));
                    let context = || {
                        format!(
                            "{way:?} to {to}, {clash:?}, {trouble:?} at request {at} of {requests}: {result:?}"
                        )
                    };
                    let state = fake.state.lock().unwrap();
                    let mut edited = false;
                    for raw_tree in &state.history {
                        let has_edited = has_synced_content(raw_tree, b"edited");
                        for content in contents {
                            let is_edited = trouble == Trouble::Edit && content == EDITED;
                            edited |= is_edited && has_edited;
                            let found = has_synced_content(raw_tree, content.as_bytes())
                                || (is_edited && edited);
                            assert!(found, "{}: {content} is gone", context());
                        }
                        assert!(!edited || has_edited, "{}: the new text is gone", context());
                        // A name in the target folder means a whole copy.
                        for (end, end_slash, end_old, end_deep) in ENDS {
                            if raw_tree.contains_key(end) && !raw_tree.contains_key(end_old) {
                                let mut count = 0usize;
                                for (path, node) in raw_tree.range::<str, _>((
                                    std::ops::Bound::Included(end_slash),
                                    std::ops::Bound::Unbounded,
                                )) {
                                    if !path.starts_with(end_slash) {
                                        break;
                                    }
                                    let rest = &path[end.len()..];
                                    assert_eq!(
                                        before_from_names.get(count).copied(),
                                        Some(rest),
                                        "{}",
                                        context()
                                    );
                                    count += 1;
                                    // Under power loss, an unsynced file becomes empty.
                                    let half = matches!(node, Node::File(text, synced) if !synced || text.is_empty());
                                    assert!(!half, "{}: half a file", context());
                                }
                                assert_eq!(count, before_from_names.len(), "{}", context());
                                // A move takes no mix of the old and the new text.
                                let deep = raw_tree.get(end_deep);
                                let whole = matches!(deep, Some(Node::File(data, true)) if data == EDITED.as_bytes() || data == b"edited");
                                assert!(way == Way::Copy || whole, "{}: {deep:?}", context());
                            }
                        }
                    }
                    // The source goes away after the whole copy is on the disk, so a stop cannot cut its delete.
                    if trouble == Trouble::Cancel && result.is_err()
                        || way == Way::Copy && trouble != Trouble::Edit
                    {
                        assert_eq!(
                            inside(&state.tree, "/vol0/from"),
                            before_from,
                            "{}",
                            context()
                        );
                    }
                    if to == "/vol1/to"
                        && !matches!(
                            trouble,
                            Trouble::LostBefore
                                | Trouble::LostAfter
                                | Trouble::Late
                                | Trouble::Broken
                                | Trouble::ReadOnly
                                | Trouble::Pull("vol1")
                        )
                    {
                        assert!(
                            state.tree.contains_key("/vol1/to/from"),
                            "{}: the old item did not come back",
                            context()
                        );
                    }
                    if way == Way::Copy
                        && !copies(&state.tree, "edited").is_empty()
                        && copies(&state.tree, EDITED).is_empty()
                    {
                        let told = result.as_ref().is_ok_and(|done| {
                            done.message.ends_with(
                                "deep changed during the copy, so its copy can be incomplete",
                            )
                        });
                        assert!(
                            told || result.is_err()
                                || state
                                    .tree
                                    .values()
                                    .filter(|node| **node == Node::File(b"edited".to_vec(), true))
                                    .count()
                                    == 2,
                            "{}",
                            context()
                        );
                    }
                    let rest = state.tree.keys().any(|path| path.contains(".cran-copy-"));
                    assert!(
                        !rest || (result.is_err() && trouble != Trouble::Cancel),
                        "{}: a rest stays",
                        context()
                    );
                    if let Trouble::Pull(vol) = trouble
                        && let Err(why) = &result
                    {
                        assert!(why.starts_with(PULLED), "{}", context());
                        assert!(
                            !rest || to.starts_with(&format!("/{vol}")),
                            "{}: a rest stays on the disk that still answers",
                            context()
                        );
                    }
                    if rest && matches!(trouble, Trouble::Broken | Trouble::ReadOnly) {
                        rests += 1;
                        assert!(
                            result
                                .as_ref()
                                .unwrap_err()
                                .contains(". The folder has the unfinished copy .cran-copy-1 now."),
                            "{}",
                            context()
                        );
                    }
                }
            }
        }
    }
    assert!(rests > 20, "{rests}");
}

#[test]
fn the_name_of_an_unfinished_copy_is_known() {
    for (name, unfinished) in [
        (".cran-copy-1", true),
        (".cran-copy-99", true),
        (".cran-copy-0", false),
        (".cran-copy-mine", false),
        ("cran-copy-1", false),
    ] {
        assert_eq!(is_unfinished(name), unfinished, "{name}");
    }
}

#[test]
fn the_rest_of_a_lost_copy_goes_away_later() {
    let fake = Fake::new(&[
        "/vol0/x",
        "/vol0/to/.cran-copy-1/half",
        "/vol0/to/.cran-copy-mine",
    ]);
    fake.run(transfer(&fake, Way::Copy, &["/vol0/x"], "/vol0/to", None))
        .unwrap();
    assert_eq!(
        fake.paths(),
        [
            "/vol0/to",
            "/vol0/to/.cran-copy-mine",
            "/vol0/to/x",
            "/vol0/x"
        ]
        .map(String::from)[..]
    );
}

#[test]
fn an_unfinished_copy_loses_no_file_that_a_person_still_uses() {
    // A file goes out of the unfinished folder into the folder above it.
    let fake = Fake::new(&["/vol0/to/.cran-copy-1/half"]);
    let done = fake
        .run(transfer(
            &fake,
            Way::Copy,
            &["/vol0/to/.cran-copy-1/half"],
            "/vol0/to",
            None,
        ))
        .unwrap();
    assert_eq!(done.places, [place("/vol0/to/half")]);
    assert_eq!(
        copies(&fake.tree(), "/vol0/to/.cran-copy-1/half"),
        ["/vol0/to/.cran-copy-1/half", "/vol0/to/half"]
    );

    // No other item gets such a name, because the next copy deletes it.
    let fake = Fake::new(&["/vol0/to/.cran-copy-1/half", "/vol0/x", "/vol1/"]);
    let before = fake.tree();
    let why = ".cran-copy-1 is the name of a copy that is not complete. Use another name.";
    for (way, to) in [
        (Way::Copy, "/vol0/to"),
        (Way::Copy, "/vol1"),
        (Way::Move, "/vol0"),
        (Way::Move, "/vol1"),
    ] {
        assert_eq!(
            fake.run(transfer(&fake, way, &["/vol0/to/.cran-copy-1"], to, None))
                .unwrap_err(),
            why,
            "{way:?} to {to}"
        );
    }
    assert_eq!(
        fake.run(new_folder("/vol1", Some(".cran-copy-1")))
            .unwrap_err(),
        why
    );
    assert_eq!(
        fake.run(rename(&fake, "/vol0/x", ".cran-copy-1"))
            .unwrap_err(),
        why
    );
    assert_eq!(fake.tree(), before);
    fake.run(rename(&fake, "/vol0/to/.cran-copy-1", "saved"))
        .unwrap();
}

#[test]
fn a_transfer_says_why_it_cannot_start() {
    let files = [
        "/vol0/a/b/c",
        "/vol0/a/x",
        "/vol0/new/",
        "/ntfs0/new/",
        "/vol0/odd/a:b",
        "/vol0/odd/link -> /vol0/a",
        "/vol0/links/l -> /vol0/a",
    ];
    let fake = Fake::new(&files);
    let run = |way, from: &str, to: &str, clash| fake.run(transfer(&fake, way, &[from], to, clash));
    for (way, from, to, why) in [
        (Way::Copy, "/vol0/a", "/vol0/a/b", "a cannot go into itself"),
        (Way::Move, "/vol0/a", "/vol0/a", "a cannot go into itself"),
        (
            Way::Move,
            "/vol0/a/x",
            "/vol0/a",
            "x is in this folder already",
        ),
        (
            Way::Copy,
            "/vol0/a",
            "/vol0/.Trash-0/files",
            "The Trash is not a folder for other files. Use Put Back.",
        ),
        (
            Way::Copy,
            "/vol0/a",
            "/vol0/gone",
            "gone: it is not there any more",
        ),
        (
            Way::Copy,
            "/vol0/odd",
            "/ntfs0/new",
            "a:b: A name on this disk cannot have :",
        ),
        (
            Way::Move,
            "/vol0/links",
            "/ntfs0/new",
            "l is a link. The other disk cannot hold links.",
        ),
        (
            Way::Move,
            "/ntfs0/new",
            "/vol0/.Trash-0",
            "The Trash is not a folder for other files. Use Put Back.",
        ),
    ] {
        let before = fake.tree();
        assert_eq!(run(way, from, to, None).unwrap_err(), why);
        assert_eq!(fake.tree(), before, "{from} to {to}");
    }
    // A secret of CranOS stays where it is, also inside a folder.
    let secret = Fake::new(&["/vol0/box/a", "/vol0/box/WIFI.KEY", "/vol1/"]);
    let why = secret
        .run(transfer(&secret, Way::Copy, &["/vol0/box"], "/vol1", None))
        .unwrap_err();
    assert_eq!(why, "WIFI.KEY holds a secret of CranOS");
    assert_eq!(
        copies(&secret.tree(), "/vol0/box/WIFI.KEY"),
        ["/vol0/box/WIFI.KEY"]
    );
    assert_eq!(inside(&secret.tree(), "/vol1"), []);
    let done = run(Way::Copy, "/vol0/links", "/ntfs0/new", None).unwrap();
    assert_eq!(
        done.message,
        "Copied 1 item to new. This disk cannot hold links, so 1 of them stayed behind"
    );
    // The window has its own names for the disks, so a message has none.
    let done = fake
        .run(transfer(&fake, Way::Copy, &["/vol0/a/x"], "/vol1", None))
        .unwrap();
    assert_eq!(done.message, "Copied 1 item");
    let done = fake
        .run(transfer(&fake, Way::Copy, &["/vol0/a/x"], "/vol1", None))
        .unwrap();
    assert_eq!(done.message, "The disk has an item with the name x already");
    fake.state.lock().unwrap().free = Some(3);
    assert_eq!(
        run(Way::Copy, "/vol0/a", "/vol0/new", None).unwrap_err(),
        "The disk has too little space. It needs 1 MB more."
    );
    // An item that stays behind needs no space.
    let skip = Fake::new(&["/vol0/a/x", "/vol1/x"]);
    skip.state.lock().unwrap().free = Some(3);
    assert_eq!(
        skip.run(transfer(
            &skip,
            Way::Copy,
            &["/vol0/a/x"],
            "/vol1",
            Some(Clash::Skip)
        ))
        .unwrap()
        .places,
        []
    );
    // A move on one disk needs no space.
    run(Way::Move, "/vol0/a", "/vol0/new", None).unwrap();

    // Windows sees no difference between these names.
    let fake = Fake::new(&["/vol0/A.txt", "/ntfs0/a.TXT"]);
    assert_eq!(
        fake.run(transfer(&fake, Way::Copy, &["/vol0/A.txt"], "/ntfs0", None))
            .unwrap()
            .asks,
        ["A.txt"]
    );
    // A program that runs keeps its files. A copy takes nothing away.
    let fake = Fake::new(&["/vol0/home/x", "/vol0/to/x"]).claim("vol0:/home", true);
    assert!(
        fake.run(transfer(&fake, Way::Move, &["/vol0/home/x"], "/vol1", None))
            .unwrap_err()
            .contains("Editor runs")
    );
    fake.run(transfer(&fake, Way::Copy, &["/vol0/home/x"], "/vol1", None))
        .unwrap();
    // The refusal of the last item comes before the first change.
    let fake = Fake::new(&["/vol0/a", "/vol0/home/x", "/vol1/"]).claim("vol0:/home", true);
    let before = fake.tree();
    assert!(
        fake.run(transfer(
            &fake,
            Way::Move,
            &["/vol0/a", "/vol0/home/x"],
            "/vol1",
            None
        ))
        .unwrap_err()
        .contains("Editor runs")
    );
    assert_eq!(fake.tree(), before);
    let fake = Fake::new(&["/vol0/x", "/vol0/to/x"]).claim("vol0:/to", true);
    assert!(
        fake.run(transfer(
            &fake,
            Way::Copy,
            &["/vol0/x"],
            "/vol0/to",
            Some(Clash::Replace)
        ))
        .unwrap_err()
        .contains("Editor runs")
    );
    fake.run(transfer(
        &fake,
        Way::Copy,
        &["/vol0/x"],
        "/vol0/to",
        Some(Clash::KeepBoth),
    ))
    .unwrap();
}

#[test]
fn a_transfer_leaves_the_folders_of_the_programs_alone() {
    let fake = Fake::new(&[
        "/vol0/b.img",
        "/vol0/cranos/images/b.img",
        "/vol0/cranos/homes/app/f",
        "/vol1/homes/x",
        "/vol1/to/",
    ]);
    let before = fake.tree();
    for (way, from, to) in [
        (Way::Move, "/vol0/cranos", "/vol1/to"),
        (Way::Move, "/vol0/cranos/homes/app", "/vol1/to"),
        (Way::Move, "/vol0/cranos/images/b.img", "/vol0"),
        (Way::Copy, "/vol0/b.img", "/vol0/cranos/images"),
        (Way::Copy, "/vol1/homes", "/vol0/cranos"),
        (Way::Copy, "/vol1/to", "/vol0/cranos/homes"),
    ] {
        for clash in [None, Some(Clash::Replace)] {
            let error = fake
                .run(transfer(&fake, way, &[from], to, clash))
                .unwrap_err();
            assert_eq!(
                error, "CranOS keeps its programs here.",
                "{way:?} {from} to {to}"
            );
        }
    }
    assert_eq!(fake.tree(), before);
    // A copy of an image and of a home is free.
    fake.run(transfer(
        &fake,
        Way::Copy,
        &["/vol0/cranos"],
        "/vol1/to",
        None,
    ))
    .unwrap();
}

#[test]
fn the_api_copies_and_moves_too() {
    let ask = |op: &str, to: Option<&str>, clash: Option<&str>| {
        Ask {
            op: op.into(),
            paths: vec!["vol0:/x".into()],
            to: to.map(Into::into),
            clash: clash.map(Into::into),
            ..Ask::default()
        }
        .change(DATE.into())
    };
    let items = vec![Seen {
        place: place("vol0:/x"),
        is_dir: None,
        size: None,
    }];
    let change = |way, clash| Change::Transfer {
        items: items.clone(),
        to: place("vol1:/to"),
        way,
        clash,
        date: DATE.into(),
    };
    assert_eq!(
        ask("copy", Some("/vol1/to"), None),
        Ok(change(Way::Copy, None))
    );
    assert_eq!(
        ask("move", Some("/vol1/to"), Some("replace")),
        Ok(change(Way::Move, Some(Clash::Replace)))
    );
    assert_eq!(
        ask("move", None, None).unwrap_err(),
        "move needs the folder \"to\""
    );
    assert_eq!(
        ask("copy", Some("/vol1/to"), Some("yes")).unwrap_err(),
        "CranOS does not know the answer yes"
    );
}

#[test]
fn a_full_disk_and_a_changed_file_have_a_text() {
    for (status, text) in [
        (STATUS_ENOSPC, "the disk is full"),
        (STATUS_EDQUOT, "the disk is full"),
        (STATUS_ESTALE, "it changed in the meantime"),
    ] {
        assert_eq!(cause(status), text);
    }
}
