extern crate alloc;

#[path = "../../cranos-kernel/src/fat32/mod.rs"]
#[allow(dead_code, unused_imports)] // The kernel uses the rest.
mod fat32;

#[path = "../../cranos-kernel/src/sync.rs"]
#[allow(dead_code)] // The kernel uses the rest.
mod sync;

use std::collections::{BTreeSet, HashMap};
use std::sync::{Arc, Mutex, MutexGuard};

macro_rules! kprintln {
    ($($arg:tt)*) => { let _ = format!($($arg)*); };
}
pub(crate) use kprintln;

const SECTOR: usize = 512;
const RESERVED: usize = 32;
const CLUSTERS: usize = 65_600;
const FAT_SECTORS: usize = (CLUSTERS + 2) * 4 / SECTOR + 1;
const EOC: usize = 0x0FFF_FFF8;
const OFF: &str = "the disk has no power";

#[derive(Default, Clone)]
struct Drive {
    base: Option<Arc<HashMap<u64, [u8; SECTOR]>>>,
    media: HashMap<u64, [u8; SECTOR]>,
    cache: Vec<(u64, [u8; SECTOR])>,
    cache_last: HashMap<u64, usize>,
    writes: usize,
    flushes: usize,
    requests: usize,
    resets: u64,
    cut: Option<(usize, u64)>,
    reset: Option<usize>,
    off: bool,
    flush_ns: u64,
    now: u64,
}

const REQUEST_NS: u64 = 100_000;
const MS: u64 = 1_000_000;
const PASS_NS: u64 = 4 * MS;

static DRIVE: Mutex<Option<Drive>> = Mutex::new(None);
static TEST: Mutex<()> = Mutex::new(());

fn drive<T>(f: impl FnOnce(&mut Drive) -> T) -> T {
    f(DRIVE
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .unwrap())
}

impl Drive {
    fn sector(&self, at: u64) -> [u8; SECTOR] {
        if let Some(&idx) = self.cache_last.get(&at) {
            return self.cache[idx].1;
        }
        if let Some(&bytes) = self.media.get(&at) {
            return bytes;
        }
        self.base
            .as_ref()
            .and_then(|base| base.get(&at))
            .copied()
            .unwrap_or([0; SECTOR])
    }

    fn freeze(&mut self) -> Self {
        self.flush();
        let mut merged = self
            .base
            .as_ref()
            .map_or_else(HashMap::new, |base| (**base).clone());
        merged.extend(std::mem::take(&mut self.media));
        self.base = Some(Arc::new(merged));
        self.clone()
    }

    fn command(&mut self) -> Result<(), &'static str> {
        let count = self.writes + self.flushes;
        if let Some((_, seed)) = self.cut.filter(|(at, _)| *at == count && !self.off) {
            self.off = true;
            let mut state = seed;
            self.cache_last.clear();
            for (sector, data) in std::mem::take(&mut self.cache) {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                // Seed 0 loses the whole cache. Seed 1 keeps it.
                if seed == 1 || seed > 1 && state >> 63 == 1 {
                    self.media.insert(sector, data);
                }
            }
        }
        self.request()
    }

    fn request(&mut self) -> Result<(), &'static str> {
        if self.reset.take_if(|at| *at == self.requests).is_some() {
            self.cache.clear();
            self.cache_last.clear();
            self.resets += 1;
        }
        self.requests += 1;
        if self.off { Err(OFF) } else { Ok(()) }
    }

    fn write(&mut self, offset: u64, data: &[u8]) {
        let (mut at, mut data) = (offset, data);
        while !data.is_empty() {
            let (sector, skip) = (at / SECTOR as u64, at as usize % SECTOR);
            let (part, rest) = data.split_at(data.len().min(SECTOR - skip));
            let bytes = if skip == 0 && part.len() == SECTOR {
                let mut full = [0u8; SECTOR];
                full.copy_from_slice(part);
                full
            } else {
                let mut partial = self.sector(sector);
                partial[skip..][..part.len()].copy_from_slice(part);
                partial
            };
            let idx = self.cache.len();
            self.cache.push((sector, bytes));
            self.cache_last.insert(sector, idx);
            at += part.len() as u64;
            data = rest;
        }
    }

    fn flush(&mut self) {
        self.cache_last.clear();
        self.media.extend(std::mem::take(&mut self.cache));
    }
}

mod cpu {
    pub fn now_nanos() -> u64 {
        super::drive(|d| d.now)
    }
}

mod nvme {
    use super::{REQUEST_NS, SECTOR, drive};
    use std::future::poll_fn;
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};
    type Result<T> = core::result::Result<T, &'static str>;

    #[derive(Clone, Copy)]
    pub struct OpenDisk {
        resets: u64,
        dirty: bool,
    }

    impl OpenDisk {
        pub fn new(_: usize) -> Result<Self> {
            Ok(Self {
                resets: drive(|d| d.resets),
                dirty: false,
            })
        }
        pub fn needs_flush(&self) -> bool {
            self.dirty
        }
        fn check(&self) -> Result<()> {
            if drive(|d| d.resets) == self.resets {
                Ok(())
            } else {
                Err("the controller started again")
            }
        }
        pub fn write(&mut self, offset: u64, data: &[u8]) -> Result<()> {
            drive(|d| d.now += REQUEST_NS);
            self.send_write(offset, data)
        }
        pub fn flush(&mut self) -> Result<()> {
            drive(|d| d.now += d.flush_ns);
            self.send_flush()
        }
        pub async fn read_later(&mut self, offset: u64, data: &mut [u8]) -> Result<()> {
            later(REQUEST_NS).await;
            self.check()?;
            read(offset, data)
        }
        pub async fn write_later(&mut self, offset: u64, data: &[u8]) -> Result<()> {
            later(REQUEST_NS).await;
            self.send_write(offset, data)
        }
        pub async fn flush_later(&mut self) -> Result<()> {
            later(drive(|d| d.flush_ns)).await;
            self.send_flush()
        }
        fn send_write(&mut self, offset: u64, data: &[u8]) -> Result<()> {
            drive(|d| d.command())?;
            self.check()?;
            self.dirty = true;
            drive(|d| {
                d.writes += 1;
                d.write(offset, data);
            });
            Ok(())
        }
        fn send_flush(&mut self) -> Result<()> {
            drive(|d| d.command())?;
            self.check()?;
            self.dirty = false;
            drive(|d| {
                d.flushes += 1;
                d.flush();
            });
            Ok(())
        }
    }

    async fn later(time: u64) {
        let end = drive(|d| d.now) + time;
        poll_fn(|_| {
            if drive(|d| d.now) < end {
                Poll::Pending
            } else {
                Poll::Ready(())
            }
        })
        .await;
    }

    pub fn poll_for<T>(work: &mut Pin<Box<dyn Future<Output = T> + Send>>, _: u64) -> Poll<T> {
        work.as_mut().poll(&mut Context::from_waker(Waker::noop()))
    }

    pub fn read_bytes(_: usize, offset: u64, data: &mut [u8]) -> Result<()> {
        drive(|d| d.now += REQUEST_NS);
        read(offset, data)
    }

    fn read(offset: u64, data: &mut [u8]) -> Result<()> {
        drive(|d| {
            d.request()?;
            for (i, byte) in data.chunks_mut(SECTOR).enumerate() {
                let at = offset + (i * SECTOR) as u64;
                let sec = at / SECTOR as u64;
                let skip = at as usize % SECTOR;
                if skip == 0 && byte.len() == SECTOR {
                    byte.copy_from_slice(&d.sector(sec));
                } else if skip + byte.len() <= SECTOR {
                    let s0 = d.sector(sec);
                    byte.copy_from_slice(&s0[skip..skip + byte.len()]);
                } else {
                    let s0 = d.sector(sec);
                    let s1 = d.sector(sec + 1);
                    let first = SECTOR - skip;
                    let rest_len = byte.len() - first;
                    byte[..first].copy_from_slice(&s0[skip..]);
                    byte[first..].copy_from_slice(&s1[..rest_len]);
                }
            }
            Ok(())
        })
    }

    pub struct GptPartition {
        pub guid: [u8; 16],
        pub disk_idx: usize,
        pub part_num: usize,
        pub kind: &'static str,
        pub start_lba: u64,
        pub sector_size: usize,
    }

    pub const MOST_NAMESPACES: usize = 8;

    pub fn late_controllers() -> usize {
        0
    }

    pub fn gpt_partitions(first: usize) -> Vec<GptPartition> {
        (first..1)
            .map(|disk_idx| GptPartition {
                guid: [1 + disk_idx as u8; 16],
                disk_idx,
                part_num: 1,
                kind: "EFI System",
                start_lba: 0,
                sector_size: SECTOR,
            })
            .collect()
    }

    pub mod background {
        pub fn poll() {
            super::drive(|d| d.now += super::REQUEST_NS);
        }
        pub async fn transfer(
            _: &super::OpenDisk,
            offset: usize,
            data: &mut [u8],
            _write: bool,
        ) -> super::Result<()> {
            super::read_bytes(0, offset as u64, data)
        }
    }
}

fn format(cluster_sectors: usize) -> MutexGuard<'static, ()> {
    let guard = TEST.lock().unwrap_or_else(|e| e.into_inner());
    while fat32::take_failure().is_some() {}
    let data = RESERVED + 2 * FAT_SECTORS;
    let mut boot = [0u8; SECTOR];
    boot[11..13].copy_from_slice(&(SECTOR as u16).to_le_bytes());
    boot[13] = cluster_sectors as u8;
    boot[14..16].copy_from_slice(&(RESERVED as u16).to_le_bytes());
    boot[16] = 2;
    boot[32..36].copy_from_slice(&((data + CLUSTERS * cluster_sectors) as u32).to_le_bytes());
    boot[36..40].copy_from_slice(&(FAT_SECTORS as u32).to_le_bytes());
    boot[44..48].copy_from_slice(&2u32.to_le_bytes());
    boot[510..].copy_from_slice(&[0x55, 0xAA]);
    let mut fat = [0u8; SECTOR];
    for cluster in 0..3 {
        fat[cluster * 4..][..4].copy_from_slice(&0x0FFF_FFFFu32.to_le_bytes());
    }
    let mut new = Drive::default();
    new.media.insert(0, boot);
    new.media.insert(RESERVED as u64, fat);
    new.media.insert((RESERVED + FAT_SECTORS) as u64, fat);
    // A used disk has old bytes in its free clusters.
    for sector in 0..400 {
        new.media
            .insert((data + cluster_sectors + sector) as u64, [b'x'; SECTOR]);
    }
    *DRIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some(new);
    mount();
    guard
}

fn mount() {
    fat32::init(0);
    assert_eq!(fat32::esp_count(), 1);
}

fn read(path: &str) -> Option<Vec<u8>> {
    match fat32::read_complete(path, 1 << 20) {
        Ok(data) => Some(data),
        Err(error) => {
            assert_eq!(error, fat32::NOT_FOUND, "{path}");
            None
        }
    }
}

fn check_filesystem() {
    let bytes = |at: usize, len: usize| {
        let mut data = vec![0; len];
        nvme::read_bytes(0, at as u64, &mut data).unwrap();
        data
    };
    let number = |data: &[u8]| data.iter().rev().fold(0, |n, byte| n << 8 | *byte as usize);
    let cluster_len = bytes(13, 1)[0] as usize * SECTOR;
    let next = |copy: usize, cluster: usize| {
        number(&bytes(
            (RESERVED + copy * FAT_SECTORS) * SECTOR + cluster * 4,
            4,
        ))
    };
    let mut used = BTreeSet::new();
    let mut chain = |mut cluster: usize, name: &str, folder: bool| {
        let mut clusters = Vec::new();
        while cluster != 0 && cluster < EOC {
            assert!(
                (2..CLUSTERS + 2).contains(&cluster),
                "{name} uses cluster {cluster}"
            );
            assert!(used.insert(cluster), "{name} shares cluster {cluster}");
            let copies = [next(0, cluster), next(1, cluster)];
            // The power can fail between the two copies while a folder grows. Readers use the first one.
            let grows = folder && copies.iter().any(|next| *next >= EOC);
            assert!(
                copies[0] == copies[1] || grows,
                "{name}: {cluster} continues with {copies:?}"
            );
            clusters.push(cluster);
            cluster = next(0, cluster);
            assert_ne!(cluster, 0, "{name} contains a free cluster");
        }
        clusters
    };
    let mut folders = vec![(String::from("/"), 2)];
    while let Some((folder, first)) = folders.pop() {
        let mut data = Vec::new();
        for cluster in chain(first, &folder, true) {
            let at = (RESERVED + 2 * FAT_SECTORS) * SECTOR + (cluster - 2) * cluster_len;
            data.extend(bytes(at, cluster_len));
        }
        for entry in data.chunks(32).take_while(|entry| entry[0] != 0) {
            if entry[0] == 0xE5 || entry[0] == b'.' || entry[11] == 0x0F {
                continue;
            }
            let name = format!("{folder}{}/", String::from_utf8_lossy(&entry[..11]));
            assert!(
                matches!(entry[11], 0x10 | 0x20),
                "{name} has the type {:#x}",
                entry[11]
            );
            let first = number(&entry[20..22]) << 16 | number(&entry[26..28]);
            if entry[11] == 0x10 {
                folders.push((name, first));
            } else {
                let size = number(&entry[28..]);
                assert_eq!(
                    chain(first, &name, false).len(),
                    size.div_ceil(cluster_len),
                    "{name}"
                );
            }
        }
    }
}

fn contents(letter: u8, len: usize) -> Vec<u8> {
    (0..len).map(|i| letter + (i / 7 % 5) as u8).collect()
}

fn cut_everywhere(name: &str, change: impl Fn() -> Result<(), &'static str>, check: impl Fn(bool)) {
    let start = drive(Drive::freeze);
    let restore = |cut| {
        drive(|d| {
            *d = Drive {
                cut,
                writes: 0,
                flushes: 0,
                ..start.clone()
            }
        });
        mount();
    };
    restore(None);
    change().unwrap();
    let commands = drive(|d| d.writes + d.flushes);
    assert!(commands > 0, "{name}");
    for cut in 0..=commands {
        for seed in 0..12 {
            restore(Some((cut, seed)));
            let done = change().is_ok();
            // The last command can end before the cut. Then the power fails after the report.
            drive(|d| {
                let _ = d.command();
                assert!(d.off && d.cache.is_empty());
                (d.off, d.cut) = (false, None);
            });
            mount();
            check_filesystem();
            check(done);
            assert_eq!(done, cut == commands, "{name}: cut {cut}");
        }
    }
    restore(None);
    change().unwrap();
}

fn wait_for_write(path: &str, data: &[u8]) -> Result<(), &'static str> {
    fat32::write_file_safe(path, data).map(|_| ())
}

fn write_later(path: &str, data: &[u8]) -> Result<(), &'static str> {
    fat32::save(path, data)?;
    assert!(fat32::is_saving() && fat32::finish(u64::MAX / 2));
    fat32::result(fat32::number()).unwrap()
}

type WriteFn = fn(&str, &[u8]) -> Result<(), &'static str>;

const WRITERS: [WriteFn; 2] = [wait_for_write, write_later];

fn cut_write(path: &str, backup: &str, new: Vec<u8>, write: WriteFn) {
    let (old, older) = (read(path), read(backup));
    cut_everywhere(
        path,
        || write(path, &new),
        |done| {
            let (now, saved) = (read(path), read(backup));
            assert!(
                now.as_ref() == Some(&new) || !done && now == old,
                "{path}, done={done}"
            );
            if now != old && old.is_some() {
                assert_eq!(saved, old, "{backup} after the change of {path}");
            } else {
                assert!(saved == older || saved == old, "{backup}");
            }
        },
    );
}

#[test]
fn a_power_loss_leaves_the_old_or_the_new_file() {
    for (cluster_sectors, write) in [
        (1, WRITERS[0]),
        (8, WRITERS[0]),
        (1, WRITERS[1]),
        (8, WRITERS[1]),
    ] {
        let _guard = format(cluster_sectors);
        cut_everywhere("a folder", || fat32::ensure_dir("/esp/EFI/cranos"), |_| {});
        for (letter, len) in [
            (b'a', 32),
            (b'f', 6000),
            (b'k', 700),
            (b'p', 0),
            (b'a', 9000),
        ] {
            cut_write(
                "/esp/EFI/cranos/SETTINGS.CFG",
                "/esp/EFI/cranos/SETTINGS.BAK",
                contents(letter, len),
                write,
            );
        }
        // A long name needs several entries. The folder gets another cluster for them.
        for number in 0..8 {
            let name = format!("/esp/EFI/cranos/a long name of file {number}");
            cut_write(
                &format!("{name}.cfg"),
                &format!("{name}.BAK"),
                contents(b'A' + number, 600),
                write,
            );
        }
        assert_eq!(
            read("/esp/EFI/cranos/SETTINGS.CFG").unwrap(),
            contents(b'a', 9000)
        );
    }
}

#[test]
fn a_change_sends_a_flush_only_where_the_order_matters() {
    let _guard = format(8);
    let flushes = |change: &dyn Fn()| {
        drive(|d| d.flushes = 0);
        change();
        drive(|d| d.flushes)
    };
    let write = |len| {
        move || drop(fat32::write_file_safe("/esp/SETTINGS.CFG", &contents(b'a', len)).unwrap())
    };
    // The file, then its entry.
    assert_eq!(flushes(&write(32)), 2);
    // The same for the backup and for the file.
    assert_eq!(flushes(&write(6000)), 4);
    assert_eq!(flushes(&write(300_000)), 4);
    assert_eq!(flushes(&|| fat32::ensure_dir("/esp/EFI").unwrap()), 2);
    assert_eq!(flushes(&|| fat32::ensure_dir("/esp/EFI").unwrap()), 0);
}

#[test]
fn a_reset_during_a_change_gives_an_error() {
    let _guard = format(8);
    fat32::write_file_safe("/esp/SETTINGS.CFG", &contents(b'a', 5000)).unwrap();
    let start = drive(Drive::freeze);
    let requests = {
        drive(|d| d.requests = 0);
        fat32::write_file_safe("/esp/SETTINGS.CFG", &contents(b'f', 5000)).unwrap();
        drive(|d| d.requests)
    };
    for at in 0..requests {
        drive(|d| {
            *d = Drive {
                reset: Some(at),
                requests: 0,
                ..start.clone()
            }
        });
        let result = fat32::write_file_safe("/esp/SETTINGS.CFG", &contents(b'f', 5000));
        let now = read("/esp/SETTINGS.CFG").unwrap();
        assert!(
            now == contents(b'a', 5000) || now == contents(b'f', 5000),
            "reset {at}"
        );
        assert!(result.is_err() || now == contents(b'f', 5000), "reset {at}");
        check_filesystem();
        // The next change opens the disk again.
        fat32::write_file_safe("/esp/SETTINGS.CFG", &contents(b'k', 5000)).unwrap();
        assert_eq!(read("/esp/SETTINGS.CFG").unwrap(), contents(b'k', 5000));
    }
}

fn work_until(end: impl Fn() -> bool) -> u64 {
    let mut longest = 0;
    while !end() {
        let start = drive(|d| d.now);
        fat32::poll();
        longest = longest.max(drive(|d| d.now) - start);
        drive(|d| d.now += PASS_NS);
    }
    longest
}

#[test]
fn a_slow_drive_does_not_stop_the_desktop() {
    const PATH: &str = "/esp/SOUND.CFG";
    let _guard = format(8);
    fat32::write_file_safe(PATH, b"start").unwrap();
    drive(|d| (d.flush_ns, d.flushes) = (2_000 * MS, 0));
    // A person drags the volume. Each step is a change.
    let mut longest = 0;
    for volume in 0..50 {
        let (start, next) = drive(|d| (d.now, d.now + 30 * MS));
        fat32::save(PATH, format!("volume {volume}").as_bytes()).unwrap();
        longest = longest.max(drive(|d| d.now) - start);
        assert_eq!(
            read(PATH).unwrap(),
            format!("volume {volume}").into_bytes(),
            "readers get the newest contents"
        );
        longest = longest.max(work_until(|| drive(|d| d.now) >= next));
    }
    assert!(fat32::is_saving());
    longest = longest.max(work_until(|| !fat32::is_saving()));
    assert_eq!(longest, 0, "the desktop stood still");
    assert_eq!(fat32::take_failure(), None);
    // The first step and the last one are on the disk. The steps between them were one write.
    assert_eq!(drive(|d| d.flushes), 2 * 4);
    assert_eq!(
        (read(PATH).unwrap(), read("/esp/SOUND.BAK").unwrap()),
        (b"volume 49".to_vec(), b"volume 0".to_vec())
    );
    check_filesystem();
    // The control: a caller that waits stands still for each flush.
    let start = drive(|d| d.now);
    fat32::write_file_safe(PATH, b"volume 50").unwrap();
    assert!(drive(|d| d.now) - start > 4 * 2_000 * MS);
}

#[test]
fn a_picture_does_not_stop_the_desktop() {
    const PATH: &str = "/esp/Pictures/Screenshots/picture 1.png";
    let _guard = format(8);
    drive(|d| d.flush_ns = 2_000 * MS);
    let picture = contents(3, 5 << 20);
    let number = fat32::save_new(PATH, picture.clone().into(), 0).unwrap();
    // The next change of a setting waits behind it.
    fat32::save("/esp/SOUND.CFG", b"after").unwrap();
    let longest = work_until(|| fat32::result(number).is_some());
    assert_eq!((longest, fat32::result(number)), (0, Some(Ok(()))));
    assert_eq!(work_until(|| !fat32::is_saving()), 0);
    assert!(fat32::read_complete(PATH, 8 << 20).unwrap() == picture);
    assert_eq!(read("/esp/SOUND.CFG").unwrap(), b"after");
    check_filesystem();
    // An older file with this name stays.
    let number = fat32::save_new(PATH, contents(4, 100).into(), 0).unwrap();
    work_until(|| !fat32::is_saving());
    assert_eq!(fat32::result(number), Some(Err(fat32::EXISTS)));
    assert!(fat32::read_complete(PATH, 8 << 20).unwrap() == picture);
    // The volume keeps its free space for the settings and the kernel. The caller tells the person.
    let number = fat32::save_new("/esp/Pictures/2.png", picture.into(), 256 << 20).unwrap();
    work_until(|| !fat32::is_saving());
    assert!(fat32::result(number).unwrap().is_err() && read("/esp/Pictures/2.png").is_none());
    assert_eq!(fat32::take_failure(), None);
    check_filesystem();
}

#[test]
fn a_power_loss_leaves_a_whole_picture_or_none() {
    let _guard = format(8);
    let (path, picture) = ("/esp/Pictures/1.png", contents(4, 9000));
    cut_everywhere(
        "a picture in a new folder",
        || {
            let number = fat32::save_new(path, picture.clone().into(), 0)?;
            assert!(fat32::finish(u64::MAX / 2));
            fat32::result(number).unwrap()
        },
        |done| match read(path) {
            Some(data) => assert!(data == picture),
            None => assert!(!done),
        },
    );
}

#[test]
fn a_power_loss_keeps_the_order_of_the_files() {
    let _guard = format(8);
    let (image, record) = ("/esp/IMAGE.DAT", "/esp/RECORD.DAT");
    write_later(image, &contents(1, 5000)).unwrap();
    write_later(record, &[1]).unwrap();
    cut_everywhere(
        "an image and its record",
        || {
            for number in 2..5 {
                fat32::save(image, &contents(number, 5000))?;
                fat32::save(record, &[number])?;
            }
            assert!(fat32::finish(u64::MAX / 2));
            fat32::result(fat32::number()).unwrap()
        },
        |done| {
            let (record, image) = (read(record).unwrap()[0], read(image).unwrap());
            assert!(
                (record..=record + 1).any(|number| image == contents(number, 5000)),
                "record {record}"
            );
            assert!(!done || record == 4);
        },
    );
}

#[test]
fn a_direct_write_waits_for_a_half_written_file() {
    let mut steps = 0;
    loop {
        let _guard = format(1);
        drive(|d| d.flush_ns = 10 * MS);
        fat32::save("/esp/a long name of a setting.cfg", &contents(1, 5000)).unwrap();
        for _ in 0..steps {
            fat32::poll();
            drive(|d| d.now += PASS_NS);
        }
        let half = fat32::is_saving();
        fat32::write_file_safe("/esp/another long name of a lock.dat", &contents(2, 5000)).unwrap();
        assert!(!fat32::is_saving(), "step {steps}");
        assert_eq!(
            read("/esp/a long name of a setting.cfg").unwrap(),
            contents(1, 5000),
            "step {steps}"
        );
        assert_eq!(
            read("/esp/another long name of a lock.dat").unwrap(),
            contents(2, 5000),
            "step {steps}"
        );
        check_filesystem();
        if !half {
            break;
        }
        steps += 1;
    }
    assert!(steps > 3, "the change had {steps} steps");
}

#[test]
fn a_reader_finds_a_file_before_it_is_on_the_disk() {
    let _guard = format(8);
    fat32::ensure_dir("/esp/EFI/cranos").unwrap();
    fat32::write_file_safe("/esp/EFI/cranos/LINUX.CFG", b"old").unwrap();
    let list = || {
        let items = fat32::list_dir("/esp/EFI/cranos").unwrap();
        items
            .into_iter()
            .map(|(name, _, size)| format!("{name} {size}"))
            .collect::<Vec<_>>()
    };
    fat32::save("/esp0/efi/cranos/linux.cfg", b"newer").unwrap();
    fat32::save("esp:EFI//cranos/a new file.txt", b"text").unwrap();
    let expected = ["LINUX.CFG 5", "a new file.txt 4"];
    assert_eq!(list(), expected);
    assert_eq!(
        fat32::read_file("/esp/EFI/cranos/LINUX.CFG", 3).unwrap(),
        b"new"
    );
    assert_eq!(
        fat32::read_complete("/esp/EFI/cranos/LINUX.CFG", 3),
        Err("ESP file exceeds size limit")
    );
    assert_eq!(read("/esp/EFI/cranos/A NEW FILE.TXT").unwrap(), b"text");
    // A change that waits for the drive goes after the others.
    fat32::write_file_safe("/esp/EFI/cranos/LINUX.CFG", b"newest").unwrap();
    assert!(!fat32::is_saving());
    assert_eq!(read("/esp/EFI/cranos/LINUX.CFG").unwrap(), b"newest");
    assert_eq!(read("/esp/EFI/cranos/LINUX.BAK").unwrap(), b"newer");
    assert_eq!(list(), ["LINUX.BAK 5", "LINUX.CFG 6", "a new file.txt 4"]);
    for bad in ["/esp", "/esp/..", "/esp9/A.CFG"] {
        assert!(fat32::save(bad, b"x").is_err(), "{bad}");
    }
    assert!(fat32::save("/esp/A.CFG", &[0; 600_000]).is_err());
}

#[test]
fn a_reset_costs_one_try() {
    let _guard = format(8);
    write_later("/esp/SETTINGS.CFG", &contents(b'a', 5000)).unwrap();
    let start = drive(Drive::freeze);
    drive(|d| d.requests = 0);
    write_later("/esp/SETTINGS.CFG", &contents(b'f', 5000)).unwrap();
    for at in 0..drive(|d| d.requests) {
        drive(|d| {
            *d = Drive {
                reset: Some(at),
                requests: 0,
                ..start.clone()
            }
        });
        write_later("/esp/SETTINGS.CFG", &contents(b'f', 5000)).unwrap();
        assert_eq!(
            read("/esp/SETTINGS.CFG").unwrap(),
            contents(b'f', 5000),
            "reset {at}"
        );
        check_filesystem();
    }
}

#[test]
fn a_disk_that_does_not_take_a_file_gives_a_message() {
    let _guard = format(8);
    fat32::write_file_safe("/esp/SETTINGS.CFG", b"old").unwrap();
    drive(|d| d.off = true);
    fat32::save("/esp/SETTINGS.CFG", b"new").unwrap();
    let number = fat32::number();
    assert_eq!(fat32::result(number), None);
    assert!(fat32::finish(u64::MAX / 2));
    assert_eq!(fat32::result(number), Some(Err(OFF)));
    assert_eq!(
        fat32::take_failure(),
        Some(("/esp0/SETTINGS.CFG".into(), OFF))
    );
    assert_eq!(fat32::take_failure(), None);
    drive(|d| d.off = false);
    assert_eq!(read("/esp/SETTINGS.CFG").unwrap(), b"old");
}

#[test]
fn a_report_after_a_fault_waits_only_a_short_time() {
    let _guard = format(8);
    fat32::write_file_safe("/esp/SETTINGS.CFG", &contents(b'a', 5000)).unwrap();
    for passes in 0..60 {
        drive(|d| d.flush_ns = 30_000 * MS);
        fat32::save("/esp/SETTINGS.CFG", &contents(b'f', 5000)).unwrap();
        for _ in 0..passes {
            fat32::poll();
            drive(|d| d.now += PASS_NS);
        }
        let start = drive(|d| {
            d.flush_ns = d.flush_ns.min(20_000 * MS);
            d.now
        });
        fat32::write_after_fault("/esp/CRASH.TXT", b"report").unwrap();
        assert!(!fat32::is_saving());
        // Three seconds for the change, then the flushes of the report.
        assert!(drive(|d| d.now) - start < 3_100 * MS + 4 * 20_000 * MS);
        assert_eq!(read("/esp/CRASH.TXT").unwrap(), b"report");
        let now = read("/esp/SETTINGS.CFG").unwrap();
        assert!(now == contents(b'a', 5000) || now == contents(b'f', 5000));
        check_filesystem();
    }
}

#[test]
fn a_kernel_update_does_not_stop_the_desktop() {
    const IMAGE: &str = "/esp/EFI/cranos/STABLE0.ELF";
    const RECORD: &str = "/esp/EFI/cranos/STABLE0.MET";
    let _guard = format(8);
    fat32::ensure_dir("/esp/EFI/cranos").unwrap();
    let old_img = contents(1, 512 << 10);
    fat32::replace_verified(IMAGE, &old_img, 128 << 20).unwrap();
    fat32::write_file_safe(RECORD, b"gen=1").unwrap();

    drive(|d| d.flush_ns = 2_000 * MS);
    let new_img = contents(2, 5 << 20);
    let img_num = fat32::replace_verified_later(IMAGE, new_img.clone().into(), 128 << 20).unwrap();
    // Settings still queue cleanly behind an in-flight kernel write.
    fat32::save("/esp/SOUND.CFG", b"after-update").unwrap();
    let longest = work_until(|| fat32::result(img_num).is_some());
    assert_eq!((longest, fat32::result(img_num)), (0, Some(Ok(()))));
    let rec_num =
        fat32::replace_verified_later(RECORD, b"gen=2".to_vec().into(), 512 << 10).unwrap();
    assert_eq!(work_until(|| fat32::result(rec_num).is_some()), 0);
    assert_eq!(fat32::result(rec_num), Some(Ok(())));
    assert_eq!(work_until(|| !fat32::is_saving()), 0);
    assert!(fat32::read_complete(IMAGE, 8 << 20).unwrap() == new_img);
    assert_eq!(read(RECORD).unwrap(), b"gen=2");
    assert_eq!(read("/esp/SOUND.CFG").unwrap(), b"after-update");
    assert_eq!(fat32::take_failure(), None);
    check_filesystem();

    // A failed verified replacement returns its error to the caller without a toast or damaging the old image.
    drive(|d| d.off = true);
    let fail_num =
        fat32::replace_verified_later(IMAGE, contents(3, 600 << 10).into(), 128 << 20).unwrap();
    assert!(fat32::finish(u64::MAX / 2));
    assert_eq!(fat32::result(fail_num), Some(Err(OFF)));
    assert_eq!(fat32::take_failure(), None);
    drive(|d| d.off = false);
    assert!(fat32::read_complete(IMAGE, 8 << 20).unwrap() == new_img);
}

#[test]
fn a_power_loss_leaves_the_old_or_new_kernel_update() {
    const IMAGE: &str = "/esp/EFI/cranos/STABLE0.ELF";
    const RECORD: &str = "/esp/EFI/cranos/STABLE0.MET";
    let _guard = format(8);
    fat32::ensure_dir("/esp/EFI/cranos").unwrap();
    let old_img = contents(1, 9000);
    let new_img = contents(2, 12_000);
    let first = fat32::replace_verified_later(IMAGE, old_img.clone().into(), 128 << 20).unwrap();
    assert!(fat32::finish(u64::MAX / 2) && fat32::result(first) == Some(Ok(())));
    let first_rec =
        fat32::replace_verified_later(RECORD, b"gen=1".to_vec().into(), 512 << 10).unwrap();
    assert!(fat32::finish(u64::MAX / 2) && fat32::result(first_rec) == Some(Ok(())));

    cut_everywhere(
        "verified kernel update",
        || {
            let n1 = fat32::replace_verified_later(IMAGE, new_img.clone().into(), 128 << 20)?;
            assert!(fat32::finish(u64::MAX / 2));
            fat32::result(n1).unwrap()?;
            let n2 = fat32::replace_verified_later(RECORD, b"gen=2".to_vec().into(), 512 << 10)?;
            assert!(fat32::finish(u64::MAX / 2));
            fat32::result(n2).unwrap()
        },
        |done| {
            let rec = read(RECORD).unwrap();
            let img = read(IMAGE).unwrap();
            if rec == b"gen=2" {
                assert_eq!(img, new_img, "record gen=2 must never point at old image");
            } else {
                assert_eq!(rec, b"gen=1");
                assert!(img == old_img || img == new_img);
                assert!(!done);
            }
        },
    );
}

#[test]
fn a_file_with_a_second_one_leaves_the_second_one_alone() {
    const KEY: &str = "/esp/EFI/cranos/STORE.KEY";
    const COPY: &str = "/esp/EFI/cranos/STORE.BAK";
    let _guard = format(8);
    fat32::ensure_dir("/esp/EFI/cranos").unwrap();
    fat32::replace_only(KEY, b"damaged").unwrap();
    fat32::replace_only(COPY, b"old").unwrap();
    // The usual write would bring the damaged contents into the good file.
    let now = |path: &str, data: &[u8]| fat32::replace_only(path, data);
    let later = |path: &str, data: &[u8]| {
        let number = fat32::replace_only_later(path, data.to_vec().into())?;
        assert!(fat32::finish(u64::MAX / 2));
        fat32::result(number).unwrap()
    };
    type DynWriteFn<'a> = &'a dyn Fn(&str, &[u8]) -> Result<(), &'static str>;
    let ways: [DynWriteFn<'_>; 2] = [&now, &later];
    for write in ways {
        cut_everywhere(
            "two files",
            || write(KEY, b"new").and_then(|()| write(COPY, b"new")),
            |done| {
                let (key, copy) = (read(KEY).unwrap(), read(COPY).unwrap());
                assert!(key == b"new" || key == b"damaged" && copy == b"old");
                assert!(copy == b"new" || copy == b"old" && !done);
            },
        );
    }
}

#[test]
fn a_power_loss_keeps_crash_mark_valid_during_write_and_remove() {
    const MARK: &str = "/esp/EFI/cranos/GSP.TRY";
    let _guard = format(8);
    fat32::ensure_dir("/esp/EFI/cranos").unwrap();

    // Writing the crash mark must survive power cuts cleanly (either absent or full "1\n").
    cut_everywhere(
        "write crash mark",
        || {
            let n = fat32::replace_verified_later(MARK, b"1\n".to_vec().into(), 64)?;
            assert!(fat32::finish(u64::MAX / 2));
            fat32::result(n).unwrap()
        },
        |done| match read(MARK) {
            Some(data) => assert_eq!(data, b"1\n"),
            None => assert!(!done),
        },
    );
    assert_eq!(read(MARK).unwrap(), b"1\n");

    // Removing the crash mark must survive power cuts cleanly (either full "1\n" or absent).
    cut_everywhere(
        "remove crash mark",
        || {
            let n = fat32::remove_later(MARK)?;
            assert!(fat32::finish(u64::MAX / 2));
            fat32::result(n).unwrap()
        },
        |done| {
            if let Some(data) = read(MARK) {
                assert_eq!(data, b"1\n");
                assert!(!done);
            }
        },
    );
    assert!(read(MARK).is_none());

    // Removing an already absent file succeeds silently.
    let n = fat32::remove_later(MARK).unwrap();
    assert!(fat32::finish(u64::MAX / 2));
    assert_eq!(fat32::result(n), Some(Ok(())));
    check_filesystem();
}
