use cranos_runtime::{
    checkpoint, drive,
    source_store::{INDEX_LIMIT, Index, Objects},
    toolchain::Id,
    worker::{EACCES, Workspace},
};
use sha2::{Digest, Sha256};
use std::collections::BTreeMap;

#[derive(Default)]
struct Memory {
    objects: BTreeMap<Id, Vec<u8>>,
    reads: usize,
    cached: bool,
}

impl Objects for Memory {
    async fn read(&mut self, id: Id, limit: usize) -> Result<Vec<u8>, &'static str> {
        self.reads += 1;
        if !self.cached {
            checkpoint().await;
        }
        let data = self.objects.get(&id).ok_or("not found")?;
        if data.len() > limit {
            return Err("too large");
        }
        Ok(data.clone())
    }
}

impl Memory {
    fn put(&mut self, bytes: &[u8]) -> Id {
        let id = Sha256::digest(bytes).into();
        self.objects.insert(id, bytes.to_vec());
        id
    }

    fn index(&mut self, text: &str) -> Result<Index, &'static str> {
        let key = self.put(text.as_bytes());
        run(Index::open(self, key))
    }
}

fn run<T>(job: impl Future<Output = T>) -> T {
    drive(job, || Ok(()))
}

fn manifest(store: &mut Memory) -> Index {
    store.put(b"src");
    store.put(b"");
    let key = format!("{:x}", Sha256::digest(b"src"));
    let empty = format!("{:x}", Sha256::digest(b""));
    store
        .index(&format!(
            "{key} 644 3 crate/lib.rs\n{empty} 644 0 empty\n{key} 755 3 tools/read me\n"
        ))
        .unwrap()
}

#[test]
fn content_identity_is_independent_of_path_and_mode() {
    let mut store = Memory::default();
    let index = manifest(&mut store);
    assert_eq!(store.objects.len(), 3);
    assert_eq!(index.total_bytes(), 6);
    assert!(!index.find("crate/lib.rs").unwrap().executable());
    assert!(index.find("tools/read me").unwrap().executable());
    assert!(
        run(index.find("empty").unwrap().load(&mut store, 0))
            .unwrap()
            .is_empty()
    );
    let mut ws = run(index.grant(&mut store, Workspace::new(1, 3), &["crate/lib.rs"])).unwrap();
    assert_eq!(ws.get("crate/lib.rs"), Some(b"src".as_slice()));
    assert_eq!(ws.get("tools/read me"), None);
    assert_eq!(ws.remove("crate/lib.rs"), Err(EACCES));
}

#[test]
fn all_paths_are_unambiguous_and_canonical() {
    let mut store = Memory::default();
    let key = "a".repeat(64);
    let row = format!("{key} 644 2");
    for path in [
        "", "/a", "../x", "a/..", "a//b", "a/./c", "a\\b", "C:/tmp", "a\r", "a\0",
    ] {
        assert!(store.index(&format!("{row} {path}\n")).is_err(), "{path:?}");
    }
    for invalid in [
        format!("{row} a"),
        format!("{row} a\n{row} a\n"),
        format!("{row} a\n{row} a-b\n{row} a/b\n"),
        format!("{row} b\n{row} a\n"),
        format!("{key} 4755 1 a\n"),
        format!("{key} 644 01 a\n"),
        format!("{key} 644 {} a\n{row} b\n", usize::MAX),
    ] {
        assert!(store.index(&invalid).is_err(), "{invalid}");
    }
}

#[test]
fn pin_and_length_are_checked_on_every_read() {
    let mut store = Memory::default();
    let pin = store.put(b"invalid");
    store.objects.insert(pin, b"other".to_vec());
    assert_eq!(
        run(Index::open(&mut store, pin)).unwrap_err(),
        "invalid source object"
    );
    store.objects.insert(pin, vec![0; INDEX_LIMIT + 1]);
    assert_eq!(run(Index::open(&mut store, pin)).unwrap_err(), "too large");
    let index = manifest(&mut store);
    let key = store.put(b"src");
    let file = index.find("crate/lib.rs").unwrap();
    assert_eq!(run(file.load(&mut store, 3)).unwrap(), b"src");
    store.objects.insert(key, b"bad".to_vec());
    assert_eq!(
        run(file.load(&mut store, 3)).unwrap_err(),
        "invalid source object"
    );
    store.put(b"src");
    let wrong = store
        .index(&format!("{:x} 644 4 file\n", Sha256::digest(b"src")))
        .unwrap();
    assert_eq!(
        run(wrong.files()[0].load(&mut store, 4)).unwrap_err(),
        "source file length mismatch"
    );
}

#[test]
fn selection_errors_precede_io_and_cancellation_drops_partial_grants() {
    let mut store = Memory::default();
    let index = manifest(&mut store);
    let names = ["crate/lib.rs", "tools/read me"];
    for invalid in [
        &names,
        &["crate/lib.rs", "crate/lib.rs"],
        &["crate/lib.rs", "missing"],
    ] {
        assert!(run(index.grant(&mut store, Workspace::new(2, 5), invalid)).is_err());
    }
    assert_eq!(store.reads, 1);
    let mut turns = 0;
    let result = drive(
        index.grant(&mut store, Workspace::default(), &names),
        || {
            turns += 1;
            if turns == 2 {
                Err(Err("cancel"))
            } else {
                Ok(())
            }
        },
    );
    assert_eq!(result.unwrap_err(), "cancel");
    assert_eq!(
        run(index.grant(&mut store, Workspace::default(), &names))
            .unwrap()
            .file_count(),
        2
    );
}

#[test]
fn grant_preflights_workspace_capacity_and_namespace_before_io() {
    let mut store = Memory::default();
    let index = manifest(&mut store);
    let mut full = Workspace::new(1, 10);
    full.insert("existing", vec![]).unwrap();
    assert!(run(index.grant(&mut store, full, &["empty"])).is_err());
    for path in ["crate", "crate/lib.rs", "crate/lib.rs/child"] {
        let mut ws = Workspace::default();
        ws.insert(path, vec![]).unwrap();
        assert!(run(index.grant(&mut store, ws, &["crate/lib.rs"])).is_err());
    }
    let mut ws = Workspace::default();
    ws.mkdir("crate/lib.rs").unwrap();
    assert!(run(index.grant(&mut store, ws, &["crate/lib.rs"])).is_err());
    assert_eq!(store.reads, 1, "only the index should have been loaded");
}

#[test]
fn cached_grants_allow_cancellation_before_and_during_io() {
    let mut store = Memory {
        cached: true,
        ..Memory::default()
    };
    store.put(b"x");
    let key = format!("{:x}", Sha256::digest(b"x"));
    let rows: String = (0..100)
        .map(|i| format!("{key} 644 1 src/{i:02}\n"))
        .collect();
    let index = store.index(&rows).unwrap();
    let names: Vec<_> = index.files().iter().map(|f| f.path()).collect();
    for stop in [1, 2] {
        let mut polls = 0;
        store.reads = 0;
        let result = drive(
            index.grant(&mut store, Workspace::default(), &names),
            || {
                polls += 1;
                if polls == stop {
                    Err(Err("cancel"))
                } else {
                    Ok(())
                }
            },
        );
        assert_eq!(result.err(), Some("cancel"));
        if stop == 1 {
            assert_eq!(store.reads, 0);
        } else {
            assert!((1..names.len()).contains(&store.reads));
        }
    }
    let ws = run(index.grant(&mut store, Workspace::default(), &names)).unwrap();
    assert_eq!(ws.file_count(), names.len());

    // Two cached objects can cross the hashing budget even in a short list.
    let data = vec![0; 96 * 1024];
    store.put(&data);
    let row = format!("{:x} 644 {}", Sha256::digest(&data), data.len());
    let index = store.index(&format!("{row} a\n{row} b\n")).unwrap();
    store.reads = 0;
    let result = drive(
        index.grant(&mut store, Workspace::default(), &["a", "b"]),
        || Err(Err("cancel")),
    );
    assert_eq!(result.err(), Some("cancel"));
    assert_eq!(store.reads, 1);
}
