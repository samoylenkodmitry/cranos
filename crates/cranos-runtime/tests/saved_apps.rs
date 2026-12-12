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

fn load(m: &Memory) -> (Journal, Option<Loaded<u64>>) {
    Journal::recover(m, 0, |id, p, elf| {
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
            program: &p,
            elf: &new,
        },
        (id > 1).then_some(Image {
            build: id - 1,
            program: &p,
            elf: &prev,
        }),
        live,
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
    restarted.checkpoint(&mut m, 8, new).unwrap();
    restarted.checkpoint(&mut m, 8, new).unwrap();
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
    let (_, a) = Journal::recover(
        &m,
        0,
        |id, _, _| if id == 2 { Err("bad ELF") } else { Ok(id) },
    )
    .unwrap();
    assert_eq!(a.unwrap().current, 1);
    for data in m.files.values_mut() {
        data.clear();
    }
    assert!(Journal::recover(&m, 0, |_, _, _| Ok(())).is_err());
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
