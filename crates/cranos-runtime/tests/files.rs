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

/// Stop before every transfer. A cancelled operation cannot update the caller
/// after a replacement starts on the same disk.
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
