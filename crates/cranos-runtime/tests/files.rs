use cranos_runtime::files::*;
use sha2::{Digest, Sha256};

const UUID: &str = "01010101010101010101010101010101";

fn grant(slot: u8, file: &str, code: &[u8]) -> String {
    format!("{slot} {file} {:x}", Sha256::digest(code))
}

fn open(slot: u8, file: &str, code: &[u8]) -> Namespace {
    let text = format!("{UUID}\n{}", grant(slot, file, code));
    Config::parse(&text).unwrap().open(file, code).unwrap()
}

struct Disk {
    data: Vec<u8>,
    limit: usize,
    drop_writes: bool,
    writes: usize,
}
impl Disk {
    fn new() -> Self {
        let mut data = header(&[1; 16]);
        data.resize(SIZE, 0);
        Self {
            data,
            limit: BANK,
            drop_writes: false,
            writes: 0,
        }
    }
}

impl Volume for Disk {
    fn read(&mut self, offset: usize, out: &mut [u8]) -> Result<()> {
        out.copy_from_slice(&self.data[offset..offset + out.len()]);
        Ok(())
    }
    fn write(&mut self, offset: usize, data: &[u8]) -> Result<()> {
        self.writes += 1;
        assert_eq!(data.len(), BANK);
        assert!(offset >= PAGE);
        if self.drop_writes {
            return Ok(());
        }
        let n = self.limit.min(data.len());
        self.data[offset..offset + n].copy_from_slice(&data[..n]);
        if self.limit != BANK {
            return Err(IO);
        }
        Ok(())
    }
}

fn message(key: &str) -> Vec<u8> {
    let mut buf = vec![0; FRAME];
    buf[..key.len()].copy_from_slice(key.as_bytes());
    buf
}
fn put(ns: &Namespace, d: &mut Disk, key: &str, value: &[u8]) -> Result<usize> {
    let mut buf = message(key);
    buf[KEY..KEY + value.len()].copy_from_slice(value);
    ns.access(d, WRITE, value.len(), &mut buf)
}
fn read(ns: &Namespace, d: &mut Disk, key: &str) -> Result<Vec<u8>> {
    let mut buf = message(key);
    let n = ns.access(d, READ, 0, &mut buf)?;
    Ok(buf[KEY..KEY + n].to_vec())
}

#[test]
fn loader_checks_identity_and_rejects_ambiguous_grants() {
    let a = grant(0, "A.ELF", b"first");
    let text = format!("{UUID}\n{a}");
    let config = Config::parse(&text).unwrap();
    assert!(config.open("A.ELF", b"second").is_none());
    assert!(config.open("B.ELF", b"first").is_none());
    for other in [
        grant(0, "B.ELF", b"b"),
        grant(2, "A.ELF", b"a"),
        grant(16, "B.ELF", b"b"),
        grant(1, "../B.ELF", b""),
        grant(1, "É.ELF", b""),
        grant(1, "B.ELF", b"") + " extra",
    ] {
        assert!(Config::parse(&format!("{text}\n{other}")).is_none());
    }
    assert!(Config::parse(&text.replace(UUID, &"0".repeat(32))).is_none());
    assert!(Config::parse(&text.replace(UUID, &"+1".repeat(16))).is_none());
    assert!(Config::parse(&(text + &" ".repeat(4096))).is_none());
}

#[test]
fn identical_code_and_keys_use_separate_slots_across_restart() {
    let mut d = Disk::new();
    let a = open(0, "A.ELF", b"x");
    let b = open(15, "B.ELF", b"x");
    put(&a, &mut d, "prefs", b"Alpha").unwrap();
    assert_eq!(read(&b, &mut d, "prefs"), Err(MISSING));
    put(&b, &mut d, "prefs", b"Beta").unwrap();
    assert_eq!(
        read(&open(0, "A.ELF", b"update"), &mut d, "prefs").unwrap(),
        b"Alpha"
    );
    assert_eq!(read(&b, &mut d, "prefs").unwrap(), b"Beta");
    let wrong = open(0, "B.ELF", b"x");
    assert_eq!(read(&wrong, &mut d, "prefs"), Err(DENIED));
    assert_eq!(put(&wrong, &mut d, "prefs", b"bad"), Err(DENIED));
    assert_eq!(d.writes, 2);
}

#[test]
fn requests_cannot_supply_paths_or_out_of_range_lengths() {
    let mut d = Disk::new();
    let a = open(1, "A.ELF", b"x");
    for name in ["", ".", "..", "../state", "a/b", "a\0b", r"a\b", "α", "a:b"] {
        assert_eq!(put(&a, &mut d, name, b"x"), Err(INVALID));
    }
    let mut msg = message("key");
    assert_eq!(
        a.access(&mut d, WRITE, MAX_FILE + 1, &mut msg),
        Err(INVALID)
    );
    assert_eq!(a.access(&mut d, READ, 1, &mut msg), Err(INVALID));
    assert_eq!(
        a.access(&mut d, WRITE, 1, &mut msg[..FRAME - 1]),
        Err(INVALID)
    );
    assert_eq!(a.access(&mut d, 0, 0, &mut msg), Err(INVALID));
    assert_eq!(d.writes, 0);
}

#[test]
fn full_quota_preserves_prior_data_and_allows_replacement() {
    let mut d = Disk::new();
    let a = open(0, "A.ELF", b"x");
    let bytes = vec![42; MAX_FILE];
    for i in 0..QUOTA / MAX_FILE {
        put(&a, &mut d, &i.to_string(), &bytes).unwrap();
    }
    let saved = d.data.clone();
    assert_eq!(put(&a, &mut d, "extra", b"x"), Err(FULL));
    assert_eq!(d.data, saved);
    assert_eq!(read(&a, &mut d, "0").unwrap(), bytes);
    put(&a, &mut d, "0", b"").unwrap();
    assert_eq!(read(&a, &mut d, "0").unwrap(), b"");
    for i in QUOTA / MAX_FILE..MAX_FILES {
        put(&a, &mut d, &i.to_string(), b"x").unwrap();
    }
    assert_eq!(put(&a, &mut d, "extra", b""), Err(FULL));
    assert_eq!(read(&a, &mut d, "1").unwrap(), bytes);
}

#[test]
fn torn_replacement_uses_the_last_complete_generation() {
    let a = open(0, "A.ELF", b"x");
    for n in [0, 1, 32, 512, PAGE, BANK - 1] {
        let mut d = Disk::new();
        put(&a, &mut d, "key", b"old").unwrap();
        put(&a, &mut d, "key", b"current").unwrap();
        d.limit = n;
        assert_eq!(put(&a, &mut d, "key", b"lost"), Err(IO));
        let restarted = open(0, "A.ELF", b"x");
        assert_eq!(read(&restarted, &mut d, "key").unwrap(), b"current");
        d.limit = BANK;
        put(&restarted, &mut d, "key", b"next").unwrap();
        assert_eq!(read(&a, &mut d, "key").unwrap(), b"next");
    }
}

#[test]
fn lost_write_and_failed_flush_return_error() {
    let a = open(0, "A.ELF", b"x");
    let mut d = Disk::new();
    d.drop_writes = true;
    assert_eq!(put(&a, &mut d, "file", b"write"), Err(IO));
    d.drop_writes = false;
    d.limit = BANK + 1; // Device accepted every byte then failed flush.
    assert_eq!(put(&a, &mut d, "file", b"write"), Err(IO));
}

#[test]
fn unreadable_snapshots_never_look_like_free_space() {
    let a = open(0, "A.ELF", b"x");
    let mut d = Disk::new();
    d.limit = 512;
    assert_eq!(put(&a, &mut d, "file", b"short"), Err(IO));
    assert_eq!(put(&a, &mut d, "file", b"bad"), Err(IO));
    assert_eq!(d.writes, 1);
    d.data[..PAGE].copy_from_slice(&header(&[2; 16]));
    assert_eq!(put(&a, &mut d, "file", b"bad"), Err(UNAVAILABLE));
    assert_eq!(d.writes, 1);
}

#[test]
fn valid_checksum_does_not_authorize_a_newer_format() {
    let a = open(0, "A.ELF", b"x");
    let mut d = Disk::new();
    put(&a, &mut d, "file", b"old").unwrap();
    put(&a, &mut d, "file", b"new").unwrap();
    d.data[PAGE + 7] = b'2';
    let sum = Sha256::digest(&d.data[PAGE..PAGE + BANK - 32]);
    d.data[PAGE + BANK - 32..PAGE + BANK].copy_from_slice(&sum);
    assert_eq!(put(&a, &mut d, "file", b"bad"), Err(IO));
    assert_eq!(d.writes, 2);
}

struct Slow(Disk);

async fn suspend() {
    let mut once = true;
    core::future::poll_fn(|cx| {
        if core::mem::take(&mut once) {
            cx.waker().wake_by_ref();
            core::task::Poll::Pending
        } else {
            core::task::Poll::Ready(())
        }
    })
    .await
}

impl AsyncVolume for Slow {
    async fn read_pages(&mut self, offset: usize, out: &mut [u8]) -> Result<()> {
        suspend().await;
        self.0.read(offset, out)
    }

    async fn write_pages(&mut self, offset: usize, data: &[u8]) -> Result<()> {
        suspend().await;
        self.0.write(offset, data)
    }
}

#[test]
fn closing_a_request_cannot_submit_later_transfers() {
    use core::task::{Context, Waker};
    let ns = open(0, "A.ELF", b"x");
    let mut context = Context::from_waker(Waker::noop());
    for polls in 1..=5 {
        let mut d = Slow(Disk::new());
        put(&ns, &mut d.0, "prefs", b"old").unwrap();
        let mut message = message("prefs");
        message[KEY..KEY + 3].copy_from_slice(b"new");
        {
            let mut task = core::pin::pin!(ns.access_async(&mut d, WRITE, 3, &mut message));
            for _ in 0..polls {
                assert!(task.as_mut().poll(&mut context).is_pending());
            }
        }
        // The fifth suspension is readback after the durable write.
        let committed = polls == 5;
        assert_eq!(d.0.writes, 1 + usize::from(committed));
        let expected = if committed { b"new" } else { b"old" };
        assert_eq!(read(&ns, &mut d.0, "prefs").unwrap(), expected);
    }
}

#[test]
fn a_read_delivers_no_bytes_before_the_last_completion() {
    use core::task::{Context, Waker};
    let ns = open(0, "A.ELF", b"x");
    let mut d = Slow(Disk::new());
    put(&ns, &mut d.0, "prefs", b"value").unwrap();
    for count in 1..=4 {
        let mut msg = message("prefs");
        let mut cx = Context::from_waker(Waker::noop());
        {
            let mut task = core::pin::pin!(ns.access_async(&mut d, READ, 0, &mut msg));
            for i in 1..=count {
                let result = task.as_mut().poll(&mut cx);
                if i < 4 {
                    assert!(result.is_pending());
                } else {
                    assert_eq!(result, core::task::Poll::Ready(Ok(5)));
                }
            }
        }
        assert_eq!(
            &msg[KEY..KEY + 5],
            if count == 4 { b"value" } else { &[0; 5] }
        );
    }
}

fn finish<T>(task: impl Future<Output = T>) -> T {
    let mut task = core::pin::pin!(task);
    for _ in 0..32 {
        if let core::task::Poll::Ready(result) = task.as_mut().poll(
            &mut core::task::Context::from_waker(core::task::Waker::noop()),
        ) {
            return result;
        }
    }
    panic!("transfer stalled");
}

#[test]
fn selection_is_read_only_and_expires_during_io() {
    use std::sync::Arc;
    for stop_owner in [false, true] {
        let source = Arc::new(open(0, "A.ELF", b"a"));
        let mut disk = Slow(Disk::new());
        put(&source, &mut disk.0, "doc", "日本語".as_bytes()).unwrap();
        put(&source, &mut disk.0, "other", b"private").unwrap();
        assert!(Selection::new(&source, "../other").is_err());
        let grant = Selection::new(&source, "doc").unwrap();
        assert!(!grant.from_owner(&Arc::new(open(0, "A.ELF", b"a"))));
        let req = grant.request().unwrap();
        let (status, bytes) = finish(req.read(&mut disk)).unwrap();
        assert_eq!(status, OK | 9);
        assert_eq!(&bytes[..3], b"doc");
        assert_eq!(&bytes[KEY..KEY + 9], "日本語".as_bytes());
        assert!(bytes[KEY + 9..].iter().all(|&x| x == 0));
        {
            let mut task = core::pin::pin!(req.read(&mut disk));
            let mut cx = core::task::Context::from_waker(core::task::Waker::noop());
            for _ in 0..3 {
                assert!(task.as_mut().poll(&mut cx).is_pending());
            }
            if stop_owner {
                drop(source);
            } else {
                drop(grant);
            }
            assert_eq!(
                task.as_mut().poll(&mut cx),
                core::task::Poll::Ready(Err(DENIED))
            );
        }
        assert_eq!(finish(req.read(&mut disk)), Err(DENIED));
        assert_eq!(disk.0.writes, 2);
    }
}

fn volume(id: u8) -> Slow {
    let mut d = Disk::new();
    d.data[..PAGE].copy_from_slice(&header(&[id; 16]));
    Slow(d)
}

#[test]
fn independent_backup_round_trip_fails_closed_and_preserves_neighbors() {
    let source = open(0, "A.ELF", b"a");
    for id in [UUID, "", "00000000000000000000000000000000", "junk"] {
        assert!(source.backup(id.as_bytes()).is_none());
    }
    let backup = source.backup("02".repeat(16).as_bytes()).unwrap();
    let target = source.backup("03".repeat(16).as_bytes()).unwrap();
    let mut src = volume(1);
    let mut dst = volume(2);
    let mut fresh = volume(3);
    let doc = vec![0x1d; MAX_FILE];
    put(&source, &mut src.0, "doc", &doc).unwrap();
    put(&source, &mut src.0, "secret", b"private").unwrap();
    let unmodified = src.0.data.clone();
    assert_eq!(
        finish(source.copy_new(&mut src, "doc", &source, &mut dst)),
        Err(DENIED)
    );
    assert_eq!(
        finish(source.copy_new(&mut src, "doc", &backup, &mut fresh)),
        Err(UNAVAILABLE)
    );
    let other = open(1, "B.ELF", b"b")
        .backup("02".repeat(16).as_bytes())
        .unwrap();
    assert_eq!(
        finish(source.copy_new(&mut src, "doc", &other, &mut dst)),
        Err(DENIED)
    );
    assert_eq!(dst.0.writes, 0);
    assert_eq!(
        finish(source.copy_new(&mut src, "doc", &backup, &mut dst)),
        Ok(MAX_FILE)
    );
    assert_eq!(finish(backup.names(&mut dst)).unwrap(), ["doc"]);
    assert_eq!(src.0.data, unmodified);
    let original = dst.0.data.clone();
    put(&target, &mut fresh.0, "kept", b"existing").unwrap();
    fresh.0.drop_writes = true;
    assert_eq!(
        finish(backup.copy_new(&mut dst, "doc", &target, &mut fresh)),
        Err(IO)
    );
    fresh.0.drop_writes = false;
    assert_eq!(
        finish(backup.copy_new(&mut dst, "doc", &target, &mut fresh)),
        Ok(MAX_FILE)
    );
    assert_eq!(read(&target, &mut fresh.0, "doc").unwrap(), doc);
    assert_eq!(read(&target, &mut fresh.0, "kept").unwrap(), b"existing");
    let writes = fresh.0.writes;
    assert_eq!(
        finish(backup.copy_new(&mut dst, "doc", &target, &mut fresh)),
        Ok(MAX_FILE)
    );
    assert_eq!(fresh.0.writes, writes);
    put(&target, &mut fresh.0, "doc", b"newer").unwrap();
    assert_eq!(
        finish(backup.copy_new(&mut dst, "doc", &target, &mut fresh)),
        Err(EXISTS)
    );
    assert_eq!(read(&target, &mut fresh.0, "doc").unwrap(), b"newer");
    assert_eq!(dst.0.data, original);
    dst.0.data[PAGE + BANK + 60] ^= 1;
    assert_eq!(
        finish(backup.copy_new(&mut dst, "doc", &target, &mut fresh)),
        Err(IO)
    );
}

#[test]
fn dropping_a_restore_unblocks_the_installations_own_writer() {
    let current = open(0, "A.ELF", b"a");
    let backup = current.backup("02".repeat(16).as_bytes()).unwrap();
    let mut archive = volume(2);
    let mut target = volume(1);
    let mut concurrent = volume(1);
    put(&backup, &mut archive.0, "state", b"saved").unwrap();
    {
        let mut transfer =
            core::pin::pin!(backup.copy_new(&mut archive, "state", &current, &mut target));
        let mut cx = core::task::Context::from_waker(core::task::Waker::noop());
        assert!(transfer.as_mut().poll(&mut cx).is_pending());
        assert_eq!(
            put(&current.clone(), &mut concurrent.0, "doc", b"x"),
            Err(BUSY)
        );
    }
    assert_eq!(target.0.writes, 0);
    put(&current, &mut target.0, "doc", b"x").unwrap();
}

/// The test looks at this disk while a save runs.
#[derive(Clone)]
struct Shared(std::sync::Arc<std::sync::Mutex<Disk>>);

impl AsyncVolume for Shared {
    async fn read_pages(&mut self, offset: usize, out: &mut [u8]) -> Result<()> {
        suspend().await;
        self.0.lock().unwrap().read(offset, out)
    }

    async fn write_pages(&mut self, offset: usize, data: &[u8]) -> Result<()> {
        suspend().await;
        self.0.lock().unwrap().write(offset, data)
    }
}

fn save_later(disk: &Shared, value: &[u8]) -> Save {
    let (ns, mut disk) = (open(0, "A.ELF", b"x"), disk.clone());
    let mut message = message("prefs");
    message[KEY..KEY + value.len()].copy_from_slice(value);
    let len = value.len();
    Save::Runs(Box::pin(async move {
        ns.access_async(&mut disk, WRITE, len, &mut message).await?;
        Ok((OK, message))
    }))
}

#[test]
fn a_save_goes_on_beside_the_program_and_tells_its_result_once() {
    let ns = open(0, "A.ELF", b"x");
    // The third case has a disk that takes only a part of the write.
    for (value, limit, result) in [(&b"new"[..], BANK, OK), (&[], BANK, OK), (b"new", 100, IO)] {
        let disk = Shared(std::sync::Arc::new(std::sync::Mutex::new(Disk::new())));
        put(&ns, &mut disk.0.lock().unwrap(), "prefs", b"old").unwrap();
        disk.0.lock().unwrap().limit = limit;
        let mut save = save_later(&disk, value);
        let mut turns = 0;
        while !save.has_ended() {
            assert!(!save.is_none() && save.event().is_none(), "the save still runs");
            save.step();
            turns += 1;
            assert!(turns < 10, "the save stopped");
        }
        assert!(turns > 3, "one turn did all the work");
        // A late turn changes nothing.
        save.step();
        let event = save.event().unwrap();
        assert_eq!(saved(event), Some(result));
        assert!(save.is_none() && save.event().is_none());
        let expected = if result == OK { value } else { b"old" };
        assert_eq!(read(&ns, &mut disk.0.lock().unwrap(), "prefs").unwrap(), expected);
    }
    for other in [0, OK, SELECTION_CHANGED, READ, DELETE, WRITE_LATER, IO] {
        assert_eq!(saved(other), None);
    }
}

#[test]
fn the_end_of_the_program_stops_its_save() {
    let disk = Shared(std::sync::Arc::new(std::sync::Mutex::new(Disk::new())));
    let mut save = save_later(&disk, b"new");
    save.step();
    save.step();
    drop(save);
    assert_eq!(disk.0.lock().unwrap().writes, 0);
    assert_eq!(std::sync::Arc::strong_count(&disk.0), 1, "the request holds the disk");
}

fn delete(ns: &Namespace, d: &mut Disk, key: &str) -> Result<usize> {
    let mut buf = message(key);
    ns.access(d, DELETE, 0, &mut buf)
}

#[test]
fn delete_reclaims_quota_and_file_slots_and_survives_torn_commit() {
    let mut d = Disk::new();
    let a = open(0, "A.ELF", b"x");
    let b = open(1, "B.ELF", b"y");
    put(&b, &mut d, "keep", b"sibling").unwrap();

    // Fill slot A to exact MAX_FILES (8 files) and QUOTA (64 KiB across 4 full files + 4 empty).
    let chunk = vec![0x5a; MAX_FILE];
    for i in 0..4 {
        put(&a, &mut d, &format!("f{i}"), &chunk).unwrap();
    }
    for i in 4..MAX_FILES {
        put(&a, &mut d, &format!("f{i}"), b"").unwrap();
    }
    assert_eq!(put(&a, &mut d, "overflow", b"z"), Err(FULL));
    assert_eq!(delete(&a, &mut d, "absent"), Err(MISSING));

    // Torn delete leaves all committed files intact on the previous bank.
    d.limit = PAGE;
    assert_eq!(delete(&a, &mut d, "f0"), Err(IO));
    assert_eq!(read(&a, &mut d, "f0").unwrap(), chunk);
    d.limit = BANK;

    // Clean delete frees both byte quota and file-slot count immediately.
    assert_eq!(delete(&a, &mut d, "f0").unwrap(), MAX_FILE);
    assert_eq!(read(&a, &mut d, "f0"), Err(MISSING));
    put(&a, &mut d, "recovered", &chunk).unwrap();
    assert_eq!(read(&a, &mut d, "recovered").unwrap(), chunk);
    // Sibling namespace untouched.
    assert_eq!(read(&b, &mut d, "keep").unwrap(), b"sibling");
}
