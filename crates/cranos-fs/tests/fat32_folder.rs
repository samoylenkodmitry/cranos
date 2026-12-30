extern crate alloc;

#[path = "../../cranos-kernel/src/fat32/mod.rs"]
#[allow(dead_code, unused_imports)] // The kernel uses the rest.
mod fat32;

#[path = "../../cranos-kernel/src/sync.rs"]
#[allow(dead_code)] // The kernel uses the rest.
mod sync;

use std::collections::{BTreeMap, BTreeSet};
use std::sync::atomic::{AtomicUsize, Ordering::Relaxed};
use std::sync::{Mutex, MutexGuard};

macro_rules! kprintln {
    ($($arg:tt)*) => { let _ = format!($($arg)*); };
}
pub(crate) use kprintln;

const SECTOR: usize = 512;
const RESERVED: usize = 32;
const CLUSTERS: usize = 65_600;
const FAT_SECTORS: usize = (CLUSTERS + 2) * 4 / SECTOR + 1;
const DATA: usize = (RESERVED + 2 * FAT_SECTORS) * SECTOR;
const EOC: usize = 0x0FFF_FFF8;

#[derive(Default, Clone)]
struct Disk {
    sectors: BTreeMap<usize, [u8; SECTOR]>,
    cluster: usize,
    writes: usize,
    cut: Option<(usize, u64)>,
}

static DISK: Mutex<Option<Disk>> = Mutex::new(None);
static TEST: Mutex<()> = Mutex::new(());

fn disk<T>(f: impl FnOnce(&mut Disk) -> T) -> T {
    f(DISK
        .lock()
        .unwrap_or_else(|e| e.into_inner())
        .as_mut()
        .unwrap())
}

impl Disk {
    fn read(&self, offset: usize, data: &mut [u8]) {
        let (first, skip) = (offset / SECTOR, offset % SECTOR);
        let last = (offset + data.len()).div_ceil(SECTOR);
        let mut sectors = vec![0; (last - first) * SECTOR];
        for (sector, bytes) in self.sectors.range(first..last) {
            sectors[(sector - first) * SECTOR..][..SECTOR].copy_from_slice(bytes);
        }
        data.copy_from_slice(&sectors[skip..][..data.len()]);
    }

    fn write(&mut self, offset: usize, data: &[u8]) {
        let (mut at, mut data) = (offset, data);
        while !data.is_empty() {
            let (part, rest) = data.split_at(data.len().min(SECTOR - at % SECTOR));
            let sector = self.sectors.entry(at / SECTOR).or_insert([0; SECTOR]);
            sector[at % SECTOR..][..part.len()].copy_from_slice(part);
            (at, data) = (at + part.len(), rest);
        }
    }
}

mod cpu {
    pub fn now_nanos() -> u64 {
        0
    }
}

static DISKS: AtomicUsize = AtomicUsize::new(1);

mod nvme {
    use super::{DISKS, Relaxed, SECTOR, disk};
    use std::pin::Pin;
    use std::task::{Context, Poll, Waker};
    type Result<T> = core::result::Result<T, &'static str>;

    pub fn read_bytes(_: usize, offset: u64, data: &mut [u8]) -> Result<()> {
        disk(|d| d.read(offset as usize, data));
        Ok(())
    }

    fn write_bytes(_: usize, offset: u64, data: &[u8]) -> Result<()> {
        disk(|d| {
            let offset = offset as usize;
            match d.cut {
                Some((cut, mut state)) if d.writes >= cut => {
                    if d.writes == cut && state != 0 {
                        for (i, part) in data.chunks(SECTOR).enumerate() {
                            state = state
                                .wrapping_mul(6_364_136_223_846_793_005)
                                .wrapping_add(1_442_695_040_888_963_407);
                            if state >> 63 == 1 {
                                d.write(offset + i * SECTOR, part);
                            }
                        }
                    }
                    d.writes += 1;
                    Err("the disk has no power")
                }
                _ => {
                    d.writes += 1;
                    d.write(offset, data);
                    Ok(())
                }
            }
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
        usize::from(DISKS.load(Relaxed) == 1)
    }

    pub fn gpt_partitions(first: usize) -> Vec<GptPartition> {
        (first..DISKS.load(Relaxed))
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

    pub struct OpenDisk;

    impl OpenDisk {
        pub fn new(_: usize) -> Result<Self> {
            Ok(Self)
        }
        pub fn needs_flush(&self) -> bool {
            true
        }
        pub fn write(&mut self, offset: u64, data: &[u8]) -> Result<()> {
            write_bytes(0, offset, data)
        }
        pub fn flush(&mut self) -> Result<()> {
            Ok(())
        }
        pub async fn read_later(&mut self, offset: u64, data: &mut [u8]) -> Result<()> {
            read_bytes(0, offset, data)
        }
        pub async fn write_later(&mut self, offset: u64, data: &[u8]) -> Result<()> {
            self.write(offset, data)
        }
        pub async fn flush_later(&mut self) -> Result<()> {
            Ok(())
        }
    }

    pub fn poll_for<T>(work: &mut Pin<Box<dyn Future<Output = T> + Send>>, _: u64) -> Poll<T> {
        work.as_mut().poll(&mut Context::from_waker(Waker::noop()))
    }

    pub mod background {
        pub fn poll() {}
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

fn mount() {
    fat32::init(0);
    assert_eq!(fat32::esp_count(), 1);
}

#[test]
fn a_late_disk_comes_after_the_volumes_from_before() {
    let _guard = format(1);
    DISKS.store(2, Relaxed);
    fat32::init(1);
    let (count, first, late) = (
        fat32::esp_count(),
        fat32::mounted_esp([1; 16]),
        fat32::mounted_esp([2; 16]),
    );
    // A new look at a disk replaces its volumes.
    fat32::init(1);
    let again = fat32::esp_count();
    DISKS.store(1, Relaxed);
    assert_eq!((count, first, late, again), (2, Some(0), Some(1), 2));
    mount();
}

fn format(cluster_sectors: usize) -> MutexGuard<'static, ()> {
    let guard = TEST.lock().unwrap_or_else(|e| e.into_inner());
    let mut boot = [0u8; SECTOR];
    boot[..11].copy_from_slice(b"\xEB\x58\x90CRANTEST");
    boot[11..13].copy_from_slice(&(SECTOR as u16).to_le_bytes());
    boot[13] = cluster_sectors as u8;
    boot[14..16].copy_from_slice(&(RESERVED as u16).to_le_bytes());
    boot[16] = 2;
    boot[21] = 0xF8;
    boot[24] = 32;
    boot[26] = 64;
    boot[32..36]
        .copy_from_slice(&((DATA / SECTOR + CLUSTERS * cluster_sectors) as u32).to_le_bytes());
    boot[36..40].copy_from_slice(&(FAT_SECTORS as u32).to_le_bytes());
    boot[44..48].copy_from_slice(&2u32.to_le_bytes());
    boot[48..50].copy_from_slice(&1u16.to_le_bytes());
    boot[50..52].copy_from_slice(&6u16.to_le_bytes());
    boot[64] = 0x80;
    boot[66] = 0x29;
    boot[71..82].copy_from_slice(b"NO NAME    ");
    boot[82..90].copy_from_slice(b"FAT32   ");
    boot[510..].copy_from_slice(&[0x55, 0xAA]);
    let mut new = Disk {
        cluster: cluster_sectors * SECTOR,
        ..Disk::default()
    };
    new.write(0, &boot);
    new.write(6 * SECTOR, &boot);
    for copy in 0..2 {
        let table = [0x0FFF_FFF8u32, 0x0FFF_FFFF, 0x0FFF_FFFF].map(u32::to_le_bytes);
        new.write(
            (RESERVED + copy * FAT_SECTORS) * SECTOR,
            table.as_flattened(),
        );
    }
    // A used disk has old bytes in its free clusters.
    new.write(DATA + new.cluster, &[b'x'; 400 * SECTOR]);
    *DISK.lock().unwrap_or_else(|e| e.into_inner()) = Some(new);
    mount();
    fat32::ensure_dir("/esp/EFI").unwrap();
    guard
}

fn bytes(at: usize, len: usize) -> Vec<u8> {
    let mut data = vec![0; len];
    disk(|d| d.read(at, &mut data));
    data
}

fn number(data: &[u8]) -> usize {
    data.iter().rev().fold(0, |n, byte| n << 8 | *byte as usize)
}

fn place(cluster: usize) -> usize {
    DATA + (cluster - 2) * disk(|d| d.cluster)
}

fn first_cluster(entry: &[u8]) -> usize {
    number(&entry[20..22]) << 16 | number(&entry[26..28])
}

fn next(cluster: usize) -> usize {
    number(&bytes(RESERVED * SECTOR + cluster * 4, 4))
}

fn clusters(folder: &str) -> Vec<usize> {
    let root = bytes(place(2), disk(|d| d.cluster));
    let entry = root
        .chunks(32)
        .find(|entry| entry.starts_with(format!("{folder:11}").as_bytes()))
        .unwrap();
    let mut clusters = vec![first_cluster(entry)];
    while next(clusters[clusters.len() - 1]) < EOC {
        clusters.push(next(clusters[clusters.len() - 1]));
    }
    clusters
}

fn folder_bytes(folder: &str) -> Vec<u8> {
    clusters(folder)
        .iter()
        .flat_map(|cluster| bytes(place(*cluster), disk(|d| d.cluster)))
        .collect()
}

fn write_folder(folder: &str, data: &[u8]) {
    let clusters = clusters(folder);
    assert_eq!(data.len(), clusters.len() * disk(|d| d.cluster));
    for (cluster, part) in clusters.iter().zip(data.chunks(disk(|d| d.cluster))) {
        disk(|d| d.write(DATA + (cluster - 2) * d.cluster, part));
    }
}

fn check_filesystem() -> usize {
    let table = |copy: usize| {
        bytes(
            (RESERVED + copy * FAT_SECTORS) * SECTOR,
            FAT_SECTORS * SECTOR,
        )
    };
    assert!(
        table(0) == table(1),
        "the copies of the table are different"
    );
    let mut used = BTreeSet::new();
    let mut chain = |mut cluster: usize, name: &str| {
        let mut clusters = Vec::new();
        while cluster != 0 && cluster < EOC {
            assert!(
                (2..CLUSTERS + 2).contains(&cluster),
                "{name} uses cluster {cluster}"
            );
            assert!(used.insert(cluster), "{name} shares cluster {cluster}");
            clusters.push(cluster);
            cluster = next(cluster);
            assert_ne!(cluster, 0, "{name} contains a free cluster");
        }
        clusters
    };
    let cluster_len = disk(|d| d.cluster);
    let mut folders = vec![(String::from("/"), 2)];
    while let Some((folder, first)) = folders.pop() {
        let data: Vec<_> = chain(first, &folder)
            .iter()
            .flat_map(|cluster| bytes(place(*cluster), cluster_len))
            .collect();
        let mut shorts = BTreeSet::new();
        for entry in data.chunks(32).take_while(|entry| entry[0] != 0) {
            if entry[0] == 0xE5 || entry[0] == b'.' || entry[11] == 0x0F {
                continue;
            }
            let name = format!("{folder}{}/", String::from_utf8_lossy(&entry[..11]));
            assert!(shorts.insert(entry[..11].to_vec()), "{name} is there twice");
            assert!(
                matches!(entry[11], 0x10 | 0x20),
                "{name} has the type {:#x}",
                entry[11]
            );
            if entry[11] == 0x10 {
                folders.push((name, first_cluster(entry)));
            } else {
                let size = number(&entry[28..]);
                assert_eq!(
                    chain(first_cluster(entry), &name).len(),
                    size.div_ceil(cluster_len),
                    "{name}"
                );
            }
        }
    }
    let in_use = table(0)[8..(CLUSTERS + 2) * 4]
        .chunks(4)
        .filter(|entry| number(entry) != 0)
        .count();
    in_use - used.len()
}

fn check_all() {
    assert_eq!(check_filesystem(), 0, "clusters without a file");
    let Some(fsck) = ["/usr/sbin/fsck.fat", "/usr/bin/fsck.fat"]
        .into_iter()
        .find(|path| std::path::Path::new(path).exists())
    else {
        assert!(std::env::var_os("CI").is_none(), "the CI needs dosfstools");
        return;
    };
    let path = std::path::Path::new(env!("CARGO_TARGET_TMPDIR")).join("fat32_folder.img");
    save_image(&path);
    let output = std::process::Command::new(fsck)
        .arg("-n")
        .arg(&path)
        .output()
        .unwrap();
    let text = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && text.lines().count() == 2,
        "{text}"
    );
}

fn save_image(path: &std::path::Path) {
    use std::os::unix::fs::FileExt;
    let file = std::fs::File::create(path).unwrap();
    // The writer does not update the number of free clusters in this sector.
    let table = bytes(RESERVED * SECTOR, (CLUSTERS + 2) * 4);
    let free = table.chunks(4).filter(|entry| number(entry) == 0).count() as u32;
    let mut info = [0u8; SECTOR];
    info[..4].copy_from_slice(b"RRaA");
    info[484..488].copy_from_slice(b"rrAa");
    info[488..492].copy_from_slice(&free.to_le_bytes());
    info[492..496].copy_from_slice(&u32::MAX.to_le_bytes());
    info[510..].copy_from_slice(&[0x55, 0xAA]);
    disk(|d| {
        d.write(SECTOR, &info);
        file.set_len((DATA + CLUSTERS * d.cluster) as u64).unwrap();
        for (sector, data) in &d.sectors {
            file.write_all_at(data, (sector * SECTOR) as u64).unwrap();
        }
    });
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

fn save(path: &str, data: &[u8]) -> Result<(), &'static str> {
    fat32::write_file_safe(path, data).map(|_| ())
}

fn contents(i: usize, len: usize) -> Vec<u8> {
    (0..len)
        .map(|at| b'a' + ((at / 7 + i) % 26) as u8)
        .collect()
}

fn path(i: usize) -> String {
    format!("/esp/EFI/a name with more than two parts, number {i:03}.txt")
}

fn fill(count: usize) {
    for i in 0..count {
        save(&path(i), &contents(i, 700)).unwrap();
    }
}

fn check_files(numbers: impl IntoIterator<Item = usize>) {
    for i in numbers {
        assert_eq!(
            read(&path(i)).as_ref(),
            Some(&contents(i, 700)),
            "{}",
            path(i)
        );
    }
}

fn cut_everywhere(change: impl Fn() -> Result<(), &'static str>, check: impl Fn(bool)) {
    let start = disk(|d| d.clone());
    let restore = |cut| {
        disk(|d| {
            *d = Disk {
                cut,
                writes: 0,
                ..start.clone()
            }
        });
        mount();
    };
    restore(None);
    change().unwrap();
    let writes = disk(|d| d.writes);
    assert!(writes > 0);
    for cut in 0..=writes {
        for seed in 0..8 {
            restore(Some((cut, seed)));
            let done = change().is_ok();
            assert_eq!(done, cut == writes, "cut {cut}");
            disk(|d| d.cut = None);
            mount();
            check(done);
        }
    }
    restore(None);
    change().unwrap();
}

fn old_folder(cluster_sectors: usize, saves: &[usize]) -> (MutexGuard<'static, ()>, usize) {
    let guard = format(cluster_sectors);
    let slots = cluster_sectors * SECTOR / 32;
    let visible = (slots - 2) / 5;
    fill(visible);
    let version = |i: usize| {
        let old = saves[i + 1..].contains(&saves[i]);
        contents(
            saves[i] + if old { i + 1 } else { 0 },
            if old { 3000 } else { 700 },
        )
    };
    // The first name after the growth.
    save(&path(saves[0]), &version(0)).unwrap();
    let mut data = folder_bytes("EFI");
    data[(2 + visible * 5) * 32..slots * 32].fill(0);
    // The older writer did not know the short names of the hidden files.
    for (i, number) in saves.iter().enumerate().skip(1) {
        fat32::ensure_dir("/esp/OLD").unwrap();
        save(&path(*number).replace("EFI", "OLD"), &version(i)).unwrap();
        let mut other = folder_bytes("OLD");
        data[(slots + i * 5) * 32..][..5 * 32].copy_from_slice(&other[2 * 32..7 * 32]);
        other[2 * 32..].fill(0);
        write_folder("OLD", &other);
    }
    write_folder("EFI", &data);
    mount();
    (guard, visible)
}

#[test]
fn a_folder_shows_all_files_after_it_grows() {
    for (cluster_sectors, count) in [(1, 12), (8, 60)] {
        let _guard = format(cluster_sectors);
        fill(count);
        check_files(0..count);
        assert_eq!(fat32::list_dir("/esp/EFI").unwrap().len(), count);
        check_all();
    }
}

#[test]
fn a_power_loss_while_a_folder_grows_keeps_the_other_files() {
    for (cluster_sectors, count) in [(1, 2), (8, 25)] {
        let _guard = format(cluster_sectors);
        fill(count);
        // The folder has too few free entries for the next name.
        cut_everywhere(
            || save(&path(count), &contents(count, 700)),
            |done| {
                check_files(0..count);
                assert!(read(&path(count)).map_or(!done, |data| data == contents(count, 700)));
                save(&path(count + 1), &contents(count + 1, 700)).unwrap();
                check_files((0..count).chain([count + 1]));
                check_filesystem();
            },
        );
        check_all();
    }
}

#[test]
fn the_longest_name_fits_into_small_clusters() {
    let _guard = format(1);
    let path = |len| format!("/esp/EFI/{}", "n".repeat(len));
    for len in [255, 254, 200] {
        save(&path(len), &contents(len, len)).unwrap();
    }
    let folder = folder_bytes("EFI");
    assert!(save(&path(256), b"too long").is_err());
    assert!(fat32::ensure_dir(&path(256)).is_err());
    assert_eq!(folder_bytes("EFI"), folder);
    for len in [255, 254, 200] {
        assert_eq!(read(&path(len)), Some(contents(len, len)));
    }
    check_all();
}

#[test]
fn a_full_folder_gives_an_error() {
    let _guard = format(1);
    let mut files = 0;
    while save(&format!("/esp/EFI/{files:03}{}", "n".repeat(200)), b"x").is_ok() {
        files += 1;
        assert!(files < 100);
    }
    assert!(files > 25, "{files}");
    assert_eq!(fat32::list_dir("/esp/EFI").unwrap().len(), files);
    check_all();
}

#[test]
fn a_part_of_a_name_after_a_power_loss_does_not_change_the_next_name() {
    let _guard = format(8);
    fill(1);
    let mut data = folder_bytes("EFI");
    // The first three parts of the second name are on the disk.
    data.copy_within(2 * 32..5 * 32, 7 * 32);
    write_folder("EFI", &data);
    save(&path(2), &contents(2, 700)).unwrap();
    check_files([0, 2]);
    check_filesystem();
}

#[test]
fn a_save_shows_the_hidden_files_of_an_older_version() {
    for cluster_sectors in [1, 8] {
        // The person saved 90 several times. Each time an error came.
        let saves: &[usize] = if cluster_sectors == 1 {
            &[90, 90, 91]
        } else {
            &[90, 90, 91, 90]
        };
        let (guard, visible) = old_folder(cluster_sectors, saves);
        assert_eq!(read(&path(90)), None);
        save(&path(92), &contents(92, 700)).unwrap();
        check_files((0..visible).chain(90..93));
        assert_eq!(fat32::list_dir("/esp/EFI").unwrap().len(), visible + 3);
        check_all();
        // The change of a visible file and a new folder also find them.
        drop(guard);
        let (guard, _) = old_folder(cluster_sectors, &[90, 91]);
        save(&path(0), b"").unwrap();
        check_files([90, 91]);
        check_all();
        drop(guard);
        let (_guard, _) = old_folder(cluster_sectors, &[90, 91]);
        fat32::ensure_dir("/esp/EFI/SUB").unwrap();
        check_files([90, 91]);
        check_all();
    }
}

#[test]
fn a_power_loss_while_hidden_files_come_back_keeps_all_files() {
    for cluster_sectors in [1, 8] {
        let (_guard, visible) = old_folder(cluster_sectors, &[90, 91, 90]);
        cut_everywhere(
            || save(&path(92), &contents(92, 700)),
            |_| {
                check_files(0..visible);
                save(&path(93), &contents(93, 700)).unwrap();
                check_files((0..visible).chain([90, 91, 93]));
                check_filesystem();
            },
        );
        check_all();
    }
}

#[test]
fn unknown_bytes_after_the_end_of_a_folder_stay() {
    type DirMutation = (&'static str, fn(&mut [u8]));
    let cases: [DirMutation; 7] = [
        ("old bytes of a file", |data| data.fill(b'x')),
        ("nothing", |data| data.fill(0)),
        ("only deleted entries", |data| {
            data.chunks_mut(32).for_each(|entry| entry[0] = 0xE5)
        }),
        ("a file with a free cluster", |data| {
            data[4 * 32 + 26] = 0xF0
        }),
        ("a file with the cluster of another file", |data| {
            data[4 * 32 + 26] = 4
        }),
        ("a file with a wrong size", |data| data[4 * 32 + 30] = 1),
        ("good entries, then old bytes", |data| {
            data[32 * 5..].fill(b'x')
        }),
    ];
    for cluster_sectors in [1, 8] {
        for (name, change) in cases {
            let (_guard, visible) = old_folder(cluster_sectors, &[90]);
            let mut data = folder_bytes("EFI");
            change(&mut data[cluster_sectors * SECTOR..]);
            write_folder("EFI", &data);
            mount();
            let table = bytes(RESERVED * SECTOR, 2 * FAT_SECTORS * SECTOR);
            let error = save(&path(91), &contents(91, 700)).unwrap_err();
            assert_eq!(
                error, "the folder on the EFI partition has unknown bytes after its end",
                "{name}"
            );
            assert!(folder_bytes("EFI") == data, "{name}");
            assert!(
                bytes(RESERVED * SECTOR, 2 * FAT_SECTORS * SECTOR) == table,
                "{name}"
            );
            check_files(0..visible);
            // The first cluster has 4 or 1 free entries. The end mark needs one of them.
            assert_eq!(
                save("/esp/EFI/SHORT.TXT", b"short").is_ok(),
                cluster_sectors == 1,
                "{name}"
            );
            check_files(0..visible);
        }
    }
}

#[test]
fn an_unclear_folder_of_an_older_version_stays() {
    // A visible file has the name of a hidden file.
    let (guard, _) = old_folder(8, &[90, 91]);
    let mut data = folder_bytes("EFI");
    let visible = data[64..64 + 5 * 32].to_vec();
    data.copy_within(133 * 32..138 * 32, 64);
    data[133 * 32..138 * 32].copy_from_slice(&visible);
    data.copy_within(64..64 + 4 * 32, 133 * 32);
    write_folder("EFI", &data);
    assert!(save(&path(92), b"new").is_err());
    assert!(folder_bytes("EFI") == data);
    drop(guard);
    // Two hidden folders have the same name, and the first one has a file.
    let (_guard, _) = old_folder(8, &[90]);
    let mut data = folder_bytes("EFI");
    for i in 0..2 {
        fat32::ensure_dir("/esp/OLD/a folder with a long name").unwrap();
        save("/esp/OLD/a folder with a long name/file", b"one").unwrap();
        let mut other = folder_bytes("OLD");
        data[(133 + i * 3) * 32..][..3 * 32].copy_from_slice(&other[64..64 + 96]);
        other[64..].fill(0);
        write_folder("OLD", &other);
    }
    write_folder("EFI", &data);
    assert!(save(&path(92), b"new").is_err());
    assert!(folder_bytes("EFI") == data);
}

#[test]
fn hidden_folders_and_empty_files_come_back() {
    let (_guard, visible) = old_folder(8, &[90, 91]);
    let empty = |i| format!("/esp/EFI/an empty file with a long name, {i}.txt");
    // Add three empty files, three copies of another one and three copies of a folder.
    let mut data = folder_bytes("EFI");
    let mut at = (128 + 10) * 32;
    for i in 0..3 {
        for path in [
            empty(i),
            empty(3),
            String::from("/esp/EFI/one folder with a long name"),
        ] {
            fat32::ensure_dir("/esp/OLD").unwrap();
            let path = path.replace("EFI", "OLD");
            if path.ends_with("txt") {
                save(&path, b"").unwrap()
            } else {
                fat32::ensure_dir(&path).unwrap()
            }
            let mut other = folder_bytes("OLD");
            let len = other[64..]
                .chunks(32)
                .position(|entry| entry[0] == 0)
                .unwrap()
                * 32;
            data[at..at + len].copy_from_slice(&other[64..64 + len]);
            at += len;
            other[64..].fill(0);
            write_folder("OLD", &other);
        }
    }
    write_folder("EFI", &data);
    save("/esp/EFI/one folder with a long name.txt", b"new").unwrap();
    check_files((0..visible).chain([90, 91]));
    for i in 0..4 {
        assert_eq!(read(&empty(i)), Some(Vec::new()));
    }
    save("/esp/EFI/one folder with a long name/file.txt", b"new").unwrap();
    assert_eq!(
        fat32::list_dir("/esp/EFI").unwrap().len(),
        visible + 2 + 4 + 2
    );
    check_filesystem();
}

#[test]
fn a_save_changes_only_its_own_folder() {
    let (_guard, _) = old_folder(8, &[90, 91]);
    // One of the visible files becomes a folder. The save goes through the old folder.
    fat32::ensure_dir("/esp/OLD/SUB").unwrap();
    let mut data = folder_bytes("EFI");
    data[64..5 * 32]
        .chunks_mut(32)
        .for_each(|entry| entry[0] = 0xE5);
    data[6 * 32..7 * 32].copy_from_slice(&folder_bytes("OLD")[64..96]);
    data[5 * 32] = 0xE5;
    write_folder("EFI", &data);
    let folder = folder_bytes("EFI");
    fat32::ensure_dir("/esp/EFI/SUB").unwrap();
    let number = fat32::save_new(
        "/esp/EFI/SUB/a new file with a long name.txt",
        b"new".to_vec().into(),
        0,
    )
    .unwrap();
    assert!(fat32::finish(u64::MAX / 2));
    assert_eq!(fat32::result(number), Some(Ok(())));
    fat32::ensure_dir("/esp/OTHER").unwrap();
    save("/esp/OTHER/a new file with a long name.txt", b"new").unwrap();
    assert!(read("/esp/OTHER/a new file with a long name.txt").is_some());
    assert!(folder_bytes("EFI") == folder);
}
