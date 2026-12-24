//! Runs the FAT32 writer of the kernel on a model of a drive with a write cache. The tests cut the
//! power before each command. The drive may have kept any part of its cache.
extern crate alloc;

#[path = "../../cranos-kernel/src/fat32.rs"]
#[allow(dead_code, unused_imports)] // The kernel uses the rest.
mod fat32;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::{Mutex, MutexGuard};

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
    media: BTreeMap<u64, [u8; SECTOR]>,
    cache: Vec<(u64, [u8; SECTOR])>,
    writes: usize,
    flushes: usize,
    /// The reads and the commands above.
    requests: usize,
    resets: u64,
    /// The drive stops before this command. The seed selects the cached sectors that it keeps.
    cut: Option<(usize, u64)>,
    /// The controller starts again before this request.
    reset: Option<usize>,
    off: bool,
}

static DRIVE: Mutex<Option<Drive>> = Mutex::new(None);
static TEST: Mutex<()> = Mutex::new(());

fn drive<T>(f: impl FnOnce(&mut Drive) -> T) -> T {
    f(DRIVE.lock().unwrap_or_else(|e| e.into_inner()).as_mut().unwrap())
}

impl Drive {
    fn sector(&self, at: u64) -> [u8; SECTOR] {
        let cached = self.cache.iter().rev().find(|(sector, _)| *sector == at);
        cached.map(|(_, data)| *data).or_else(|| self.media.get(&at).copied()).unwrap_or([0; SECTOR])
    }

    fn command(&mut self) -> Result<(), &'static str> {
        let count = self.writes + self.flushes;
        if let Some((_, seed)) = self.cut.filter(|(at, _)| *at == count && !self.off) {
            self.off = true;
            let mut state = seed;
            for (sector, data) in std::mem::take(&mut self.cache) {
                state = state.wrapping_mul(6_364_136_223_846_793_005).wrapping_add(1_442_695_040_888_963_407);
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
            let mut bytes = self.sector(sector);
            bytes[skip..][..part.len()].copy_from_slice(part);
            self.cache.push((sector, bytes));
            at += part.len() as u64;
            data = rest;
        }
    }

    fn flush(&mut self) {
        self.media.extend(std::mem::take(&mut self.cache));
    }
}

/// The part of the driver that the writer uses.
mod nvme {
    use super::{SECTOR, drive};
    type Result<T> = core::result::Result<T, &'static str>;

    #[derive(Clone, Copy)]
    pub struct OpenDisk {
        resets: u64,
        dirty: bool,
    }

    impl OpenDisk {
        pub fn new(_: usize) -> Result<Self> {
            Ok(Self { resets: drive(|d| d.resets), dirty: false })
        }
        pub fn needs_flush(&self) -> bool {
            self.dirty
        }
        fn check(&self) -> Result<()> {
            if drive(|d| d.resets) == self.resets { Ok(()) } else { Err("the controller started again") }
        }
        pub fn write(&mut self, offset: u64, data: &[u8]) -> Result<()> {
            drive(|d| d.command())?;
            self.check()?;
            self.dirty = true;
            drive(|d| {
                d.writes += 1;
                d.write(offset, data);
            });
            Ok(())
        }
        pub fn flush(&mut self) -> Result<()> {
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

    pub fn read_bytes(_: usize, offset: u64, data: &mut [u8]) -> Result<()> {
        drive(|d| {
            d.request()?;
            for (i, byte) in data.chunks_mut(SECTOR).enumerate() {
                let at = offset + (i * SECTOR) as u64;
                let skip = at as usize % SECTOR;
                let both = [d.sector(at / SECTOR as u64), d.sector(at / SECTOR as u64 + 1)].concat();
                byte.copy_from_slice(&both[skip..][..byte.len()]);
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

    pub fn gpt_partitions() -> Vec<GptPartition> {
        vec![GptPartition {
            guid: [1; 16],
            disk_idx: 0,
            part_num: 1,
            kind: "EFI System",
            start_lba: 0,
            sector_size: SECTOR,
        }]
    }

    pub mod background {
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

/// A new filesystem on a new drive.
fn format(cluster_sectors: usize) -> MutexGuard<'static, ()> {
    let guard = TEST.lock().unwrap_or_else(|e| e.into_inner());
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
        new.media.insert((data + cluster_sectors + sector) as u64, [b'x'; SECTOR]);
    }
    *DRIVE.lock().unwrap_or_else(|e| e.into_inner()) = Some(new);
    assert_eq!(fat32::init(), 1);
    guard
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

/// Each file has a whole chain of its own. Both copies of the table agree about it.
fn check_filesystem() {
    let bytes = |at: usize, len: usize| {
        let mut data = vec![0; len];
        nvme::read_bytes(0, at as u64, &mut data).unwrap();
        data
    };
    let number = |data: &[u8]| data.iter().rev().fold(0, |n, byte| n << 8 | *byte as usize);
    let cluster_len = bytes(13, 1)[0] as usize * SECTOR;
    let next = |copy: usize, cluster: usize| {
        number(&bytes((RESERVED + copy * FAT_SECTORS) * SECTOR + cluster * 4, 4))
    };
    let mut used = BTreeSet::new();
    let mut chain = |mut cluster: usize, name: &str, folder: bool| {
        let mut clusters = Vec::new();
        while cluster != 0 && cluster < EOC {
            assert!((2..CLUSTERS + 2).contains(&cluster), "{name} uses cluster {cluster}");
            assert!(used.insert(cluster), "{name} shares cluster {cluster}");
            let copies = [next(0, cluster), next(1, cluster)];
            // The power can fail between the two copies while a folder grows. Readers use the first one.
            let grows = folder && copies.iter().any(|next| *next >= EOC);
            assert!(copies[0] == copies[1] || grows, "{name}: {cluster} continues with {copies:?}");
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
            assert!(matches!(entry[11], 0x10 | 0x20), "{name} has the type {:#x}", entry[11]);
            let first = number(&entry[20..22]) << 16 | number(&entry[26..28]);
            if entry[11] == 0x10 {
                folders.push((name, first));
            } else {
                let size = number(&entry[28..]);
                assert_eq!(chain(first, &name, false).len(), size.div_ceil(cluster_len), "{name}");
            }
        }
    }
}

fn contents(letter: u8, len: usize) -> Vec<u8> {
    (0..len).map(|i| letter + (i / 7 % 5) as u8).collect()
}

/// Runs `change` once without a fault. Then it cuts the power before each command of the change.
fn cut_everywhere(name: &str, change: impl Fn() -> Result<(), &'static str>, check: impl Fn(bool)) {
    let start = drive(|d| {
        d.flush();
        d.clone()
    });
    let restore = |cut| {
        drive(|d| *d = Drive { cut, writes: 0, flushes: 0, ..start.clone() });
        assert_eq!(fat32::init(), 1);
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
            assert_eq!(fat32::init(), 1);
            check_filesystem();
            check(done);
            assert_eq!(done, cut == commands, "{name}: cut {cut}");
        }
    }
    restore(None);
    change().unwrap();
}

/// The writer of the kernel changes the file. After each cut the name has the old or the new contents.
fn cut_write(path: &str, backup: &str, new: Vec<u8>) {
    let (old, older) = (read(path), read(backup));
    cut_everywhere(
        path,
        || fat32::write_file_safe(path, &new).map(|_| ()),
        |done| {
            let (now, saved) = (read(path), read(backup));
            assert!(now.as_ref() == Some(&new) || !done && now == old, "{path}, done={done}");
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
    for cluster_sectors in [1, 8] {
        let _guard = format(cluster_sectors);
        cut_everywhere("a folder", || fat32::ensure_dir("/esp/EFI/cranos"), |_| {});
        for (letter, len) in [(b'a', 32), (b'f', 6000), (b'k', 700), (b'p', 0), (b'a', 9000)] {
            cut_write("/esp/EFI/cranos/SETTINGS.CFG", "/esp/EFI/cranos/SETTINGS.BAK", contents(letter, len));
        }
        // A long name needs several entries. The folder gets another cluster for them.
        for number in 0..8 {
            let name = format!("/esp/EFI/cranos/a long name of file {number}");
            cut_write(&format!("{name}.cfg"), &format!("{name}.BAK"), contents(b'A' + number, 600));
        }
        assert_eq!(read("/esp/EFI/cranos/SETTINGS.CFG").unwrap(), contents(b'a', 9000));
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
    let write = |len| move || drop(fat32::write_file_safe("/esp/SETTINGS.CFG", &contents(b'a', len)).unwrap());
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
    let start = drive(|d| {
        d.flush();
        d.clone()
    });
    let requests = {
        drive(|d| d.requests = 0);
        fat32::write_file_safe("/esp/SETTINGS.CFG", &contents(b'f', 5000)).unwrap();
        drive(|d| d.requests)
    };
    for at in 0..requests {
        drive(|d| *d = Drive { reset: Some(at), requests: 0, ..start.clone() });
        let result = fat32::write_file_safe("/esp/SETTINGS.CFG", &contents(b'f', 5000));
        let now = read("/esp/SETTINGS.CFG").unwrap();
        assert!(now == contents(b'a', 5000) || now == contents(b'f', 5000), "reset {at}");
        assert!(result.is_err() || now == contents(b'f', 5000), "reset {at}");
        check_filesystem();
        // The next change opens the disk again.
        fat32::write_file_safe("/esp/SETTINGS.CFG", &contents(b'k', 5000)).unwrap();
        assert_eq!(read("/esp/SETTINGS.CFG").unwrap(), contents(b'k', 5000));
    }
}
