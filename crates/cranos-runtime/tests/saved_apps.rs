use cranos_runtime::{
    builder::Builds,
    interactive::{Clock, Program, State},
    saved_apps::{Disk, Image, Journal, Loaded},
};
use std::collections::BTreeMap;

#[derive(Default, Clone)]
struct Memory {
    files: BTreeMap<String, Vec<u8>>,
    writes: Vec<String>,
    fail: Option<usize>,
}

impl Disk for Memory {
    fn read(&self, path: &str, limit: usize) -> Result<Option<Vec<u8>>, &'static str> {
        Ok(self
            .files
            .get(path)
            .map(|data| data[..data.len().min(limit)].to_vec()))
    }
    fn write(&mut self, path: &str, data: &[u8]) -> Result<(), &'static str> {
        if self.fail == Some(self.writes.len()) {
            return Err("disk full");
        }
        self.writes.push(path.into());
        self.files.insert(path.into(), data.into());
        Ok(())
    }
}

fn load(m: &Memory) -> (Journal, Option<Loaded<u64, State>>) {
    Journal::recover(m, 0, State::restore, |name, image, _| {
        let id = image.build;
        let p = Program::parse(name, image.source, image.metadata)?;
        let elf = image.elf;
        assert_eq!(p.counter, "Laps");
        assert_eq!(p.source, "Plus: count+=1;");
        assert_eq!(elf, [id as u8; 18]);
        Ok(id)
    })
    .unwrap()
}

fn publish(m: &mut Memory, j: &mut Journal, id: u64) -> Result<(), &'static str> {
    let p = Program::parse("Watch", "Plus: count+=1;", "Laps").unwrap();
    let new = [id as u8; 18];
    let prev = [(id - 1) as u8; 18];
    let live = State {
        ms: id * 100,
        count: id,
        running: true,
    };
    j.save(
        m,
        "Watch",
        1,
        Image {
            build: id,
            source: &p.source,
            metadata: &p.counter,
            elf: &new,
        },
        (id > 1).then_some(Image {
            build: id - 1,
            source: &p.source,
            metadata: &p.counter,
            elf: &prev,
        }),
        live.snapshot(),
    )
}

#[test]
fn restore_paused_with_prior_revision_and_no_id_reuse() {
    let mut m = Memory::default();
    let mut j = load(&m).0;
    publish(&mut m, &mut j, 9).unwrap();
    let (mut restarted, saved) = load(&m);
    let data = saved.unwrap();
    assert_eq!(
        (
            data.name.as_str(),
            data.instance,
            data.current,
            data.previous
        ),
        ("Watch", 1, 9, Some(8))
    );
    assert_eq!(
        Clock::paused(data.state).read(54321),
        State {
            ms: 900,
            count: 9,
            running: false
        }
    );
    let mut builds = Builds::new();
    builds.reserve_through(9);
    builds.reserve_through(3);
    assert_eq!(builds.begin(), 10);
    let new = State {
        ms: 1700,
        count: 10,
        running: true,
    };
    restarted.checkpoint(&mut m, 8, new.snapshot()).unwrap();
    restarted.checkpoint(&mut m, 8, new.snapshot()).unwrap();
    let undo = load(&m).1.unwrap();
    assert_eq!(
        (undo.current, undo.previous, undo.state.ms, undo.state.count),
        (8, Some(9), 1700, 10)
    );
    assert_eq!(m.writes.len(), 3);
    assert!(m.writes[2].starts_with("/esp/CRDAT"));
}

#[test]
fn interrupted_save_never_pairs_old_state_with_new_code() {
    for offset in 0..=1 {
        let mut m = Memory::default();
        let mut j = load(&m).0;
        publish(&mut m, &mut j, 1).unwrap();
        m.fail = Some(m.writes.len() + offset);
        assert!(publish(&mut m, &mut j, 2).is_err());
        let restored = load(&m).1.unwrap();
        assert_eq!((restored.current, restored.state.ms), (1, 100));
        m.fail = None;
        publish(&mut m, &mut j, 3).unwrap();
        let restored = load(&m).1.unwrap();
        assert_eq!((restored.current, restored.state.ms), (3, 300));
    }
}

#[test]
fn truncated_commit_damaged_executable_or_failed_validation_uses_complete_fallback() {
    let mut m = Memory::default();
    let mut j = load(&m).0;
    publish(&mut m, &mut j, 1).unwrap();
    publish(&mut m, &mut j, 2).unwrap();
    for path in &m.writes[2..] {
        let mut damaged = m.clone();
        let bytes = damaged.files.get_mut(path).unwrap();
        let i = bytes.len() / 2;
        bytes[i] ^= 64;
        assert_eq!(load(&damaged).1.unwrap().current, 1);
        damaged.files.get_mut(path).unwrap().truncate(5);
        let (mut recovered, app) = load(&damaged);
        assert_eq!(app.unwrap().current, 1);
        publish(&mut damaged, &mut recovered, 3).unwrap();
        assert_eq!(load(&damaged).1.unwrap().current, 3);
    }
    let (_, a) = Journal::recover(&m, 0, State::restore, |_, image, _| {
        if image.build == 2 {
            Err("bad ELF")
        } else {
            Ok(image.build)
        }
    })
    .unwrap();
    assert_eq!(a.unwrap().current, 1);
    for data in m.files.values_mut() {
        data.clear();
    }
    assert!(Journal::recover(&m, 0, State::restore, |_, _, _| Ok(())).is_err());
}

#[test]
fn forget_is_durable_and_write_failure_is_retryable() {
    let mut m = Memory::default();
    let mut j = load(&m).0;
    publish(&mut m, &mut j, 2).unwrap();
    m.fail = Some(m.writes.len());
    assert!(j.forget(&mut m).is_err());
    assert_eq!(load(&m).1.unwrap().current, 2);
    m.fail = None;
    j.forget(&mut m).unwrap();
    let (mut j, old) = load(&m);
    assert!(old.is_none());
    publish(&mut m, &mut j, 5).unwrap();
    assert_eq!(load(&m).1.unwrap().current, 5);
}

use cranos_runtime::saved_apps::{PAYLOAD_MAX, Snapshot};
use sha2::{Digest, Sha256};

fn document(input: &[u8]) -> Snapshot {
    Snapshot {
        schema: 43,
        bytes: input.to_vec(),
    }
}

fn revision(build: u64) -> Image<'static> {
    Image {
        build,
        source: "fn edit() {}",
        metadata: "text/plain",
        elf: b"executable",
    }
}

fn open_document(m: &Memory) -> (Journal, Loaded<u64, Snapshot>) {
    let (j, app) = Journal::recover(
        m,
        1,
        |data| Ok(data.clone()),
        |_, img, _| {
            assert_eq!(img.metadata, "text/plain");
            Ok(img.build)
        },
    )
    .unwrap();
    (j, app.unwrap())
}

#[test]
fn two_consumers_own_their_formats_and_recover_independently() {
    let mut m = Memory::default();
    publish(&mut m, &mut load(&Memory::default()).0, 1).unwrap();
    let (mut second, _) = Journal::recover(&m, 1, State::restore, |_, _, _| Ok(())).unwrap();
    let body = document("Белград\n🌒\0".as_bytes());
    second
        .save(
            &mut m,
            "Diary",
            2,
            revision(3),
            Some(revision(2)),
            body.clone(),
        )
        .unwrap();
    let (mut j, app) = open_document(&m);
    assert_eq!(app.state, body);
    let large = document(&vec![0xff; PAYLOAD_MAX]);
    j.checkpoint(&mut m, 2, large.clone()).unwrap();
    let (_, app) = open_document(&m);
    assert_eq!(app.state, large);
    assert_eq!(app.current, 2);
    assert_eq!(load(&m).1.unwrap().state.count, 1);
    let n = m.writes.len();
    for (build, payload) in [
        (3, document(&vec![0; PAYLOAD_MAX + 1])),
        (2, State::default().snapshot()),
        (9, body.clone()),
        (0, body.clone()),
    ] {
        assert!(j.checkpoint(&mut m, build, payload).is_err());
    }
    assert!(
        j.save(
            &mut m,
            "Diary",
            2,
            revision(4),
            None,
            State::default().snapshot()
        )
        .is_err()
    );
    assert_eq!(m.writes.len(), n);
    m.fail = Some(n);
    assert!(j.checkpoint(&mut m, 3, body.clone()).is_err());
    assert_eq!(open_document(&m).1.state, large);
    m.fail = None;
    j.checkpoint(&mut m, 3, body.clone()).unwrap();
    assert_eq!(open_document(&m).1.state, body);
}

#[test]
fn old_image_reopens_without_writes_and_survives_failed_upgrade() {
    // Reproduce the public v1 format independently of the current writer.
    let mut m = Memory::default();
    let mut code = b"CRAPP001".to_vec();
    code.extend(1u64.to_le_bytes());
    code.extend(5u32.to_le_bytes());
    code.extend(b"Watch");
    code.extend(1u64.to_le_bytes());
    for field in ["Plus: count+=1;".as_bytes(), b"Laps", &[1; 18]] {
        code.extend((field.len() as u32).to_le_bytes());
        code.extend(field);
    }
    let mut data = b"CRDAT001".to_vec();
    data.extend(1u64.to_le_bytes());
    data.push(1);
    data.extend(Sha256::digest(&code));
    for v in [1u64, 1708, 2] {
        data.extend(v.to_le_bytes());
    }
    data.extend(Sha256::digest(&data));
    m.files.insert("/esp/CRAPP0B.DAT".into(), code);
    m.files.insert("/esp/CRDAT0B.DAT".into(), data);
    let (mut journal, app) = load(&m);
    let state = app.unwrap().state;
    assert_eq!(
        state,
        State {
            ms: 1708,
            count: 2,
            running: false
        }
    );
    assert!(m.writes.is_empty());
    m.fail = Some(1);
    assert!(publish(&mut m, &mut journal, 2).is_err());
    assert_eq!(load(&m).1.unwrap().state, state);
    m.fail = None;
    let updated = State { count: 3, ..state };
    journal.checkpoint(&mut m, 1, updated.snapshot()).unwrap();
    let (mut journal, app) = load(&m);
    assert_eq!(app.unwrap().state, updated);
    publish(&mut m, &mut journal, 2).unwrap();
    let mut unknown = m.clone();
    unknown.files.get_mut("/esp/CRDAT0B.DAT").unwrap()[..8].copy_from_slice(b"CRDAT099");
    assert!(Journal::recover(&unknown, 0, State::restore, |_, _, _| Ok(())).is_err());
    assert_eq!(load(&m).1.unwrap().previous, Some(1));
}

#[test]
fn migration_preserves_both_datasets_across_exhaustion_damage_and_undo() {
    use cranos_runtime::saved_apps::Rollback;
    let mut m = Memory::default();
    let (mut j, _) = Journal::recover(&m, 1, State::restore, |_, _, _| Ok(())).unwrap();
    let old = document("title=Белград".as_bytes());
    j.save(&mut m, "Diary", 2, revision(2), None, old.clone())
        .unwrap();
    let new = Snapshot {
        schema: 44,
        bytes: "Белград".as_bytes().to_vec(),
    };
    let upgrade = |m: &mut Memory, j: &mut Journal, data: Snapshot| {
        j.publish(
            m,
            "Diary",
            2,
            revision(3),
            Some(Rollback {
                image: revision(2),
                separate: Some(data),
            }),
            new.clone(),
        )
    };
    let count = m.writes.len();
    assert!(upgrade(&mut m, &mut j, document(b"different")).is_err());
    assert_eq!(m.writes.len(), count);
    for after in [0, 1] {
        m.fail = Some(m.writes.len() + after);
        assert_eq!(upgrade(&mut m, &mut j, old.clone()), Err("disk full"));
        let before = open_document(&m).1;
        assert_eq!((before.current, &before.state), (2, &old));
        assert!(before.previous_state.is_none());
    }
    m.fail = None;
    upgrade(&mut m, &mut j, old.clone()).unwrap();
    let mut broken = m.clone();
    let record = broken.files.get_mut("/esp/CRDAT1A.DAT").unwrap();
    assert!(record.starts_with(b"CRDAT003"));
    record.truncate(record.len() - 1);
    assert_eq!(open_document(&broken).1.state, old);
    let (mut j, app) = open_document(&m);
    assert_eq!(app.state, new);
    assert_eq!(app.previous_state.as_ref(), Some(&old));
    let edited = Snapshot {
        schema: 44,
        bytes: vec![4; PAYLOAD_MAX],
    };
    j.checkpoint(&mut m, 3, edited.clone()).unwrap();
    assert!(j.checkpoint(&mut m, 2, document(b"forged")).is_err());
    m.fail = Some(m.writes.len());
    assert_eq!(j.checkpoint(&mut m, 2, old.clone()), Err("disk full"));
    assert_eq!(open_document(&m).1.state, edited);
    m.fail = None;
    j.checkpoint(&mut m, 2, old.clone()).unwrap();
    let (mut j, app) = open_document(&m);
    assert_eq!((app.current, app.previous), (2, Some(3)));
    assert_eq!(app.state, old);
    assert_eq!(app.previous_state.as_ref(), Some(&edited));
    let changed = document(&vec![7; PAYLOAD_MAX]);
    j.checkpoint(&mut m, 2, changed.clone()).unwrap();
    let (mut j, app) = open_document(&m);
    assert_eq!(app.state, changed);
    j.checkpoint(&mut m, 3, edited.clone()).unwrap();
    let (mut j, app) = open_document(&m);
    assert_eq!((app.current, app.previous), (3, Some(2)));
    assert_eq!(app.state, edited);
    assert_eq!(app.previous_state, Some(changed));
    j.save(
        &mut m,
        "Diary",
        2,
        revision(4),
        Some(revision(3)),
        edited.clone(),
    )
    .unwrap();
    let (_, app) = open_document(&m);
    assert_eq!(app.current, 4);
    assert_eq!(app.state, edited);
    assert!(app.previous_state.is_none());
}
