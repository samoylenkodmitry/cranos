//! What a person can change on a volume.
//!
//! The service writes as the administrator of a Linux system. These rules keep it out of the files
//! of an installed system, out of files in use and off the disks of a Windows that sleeps.

use alloc::{string::String, vec::Vec};

use super::{Disk, Fault, Place, Storage, names, trash::TRASH};
use crate::storage_service::FsKind;

/// Start of `hiberfil.sys` that decides about the sleep of Windows.
pub const HIBERFILE_BYTES: usize = 4096;
/// Name of the file in the root of a Windows disk.
pub const HIBERFILE: &str = "hiberfil.sys";

/// Text for a person whose Windows sleeps.
pub const WINDOWS_SLEEPS: &str = "Windows is not fully shut down. Start Windows and shut it down completely to change files here.";

/// Who can open a volume now.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Access {
    /// `storage-service` holds the volume and can write.
    Write,
    /// `storage-service` does not run. It can open the volume after its start.
    Later,
    /// Nobody can write. The text says why.
    Closed(&'static str),
}

/// Facts about a partition that decide who can write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Partition<'a> {
    pub fs: FsKind,
    pub boot: bool,
    /// Name of the owner from the lease table of the storage service.
    pub owner: &'a str,
    /// The service mounted it for writing.
    pub rw: bool,
    /// The driver of the disk can write.
    pub writable_disk: bool,
    pub service_runs: bool,
    /// The processor can run the service.
    pub service_can_run: bool,
    /// The running service keeps a request inside its volume and follows no link on the way.
    pub service_keeps_inside: bool,
    /// Reason why the service opens each disk for reading, for example a Linux that sleeps.
    pub closed: Option<&'static str>,
    /// Reason why Windows closes this volume.
    pub windows: Option<&'static str>,
}

/// Finds the file system with this label.
pub fn kind_of(label: &str) -> FsKind {
    const KINDS: [FsKind; 8] = [
        FsKind::Ext4,
        FsKind::Ntfs,
        FsKind::Btrfs,
        FsKind::Xfs,
        FsKind::Exfat,
        FsKind::Vfat,
        FsKind::F2fs,
        FsKind::Iso9660,
    ];
    KINDS
        .into_iter()
        .find(|kind| kind.label() == label)
        .unwrap_or(FsKind::Unknown)
}

/// Decides who can write to a partition.
pub fn access(part: Partition) -> Access {
    if part.boot {
        return Access::Closed("CranOS starts from this volume, so Files does not change it.");
    }
    if part.fs == FsKind::Iso9660 {
        return Access::Closed("A disc image cannot change.");
    }
    // The driver can write, but no test covers changes of Files on NTFS yet.
    if part.fs == FsKind::Ntfs {
        return Access::Closed(
            "Files does not change Windows disks with NTFS yet. It can read them.",
        );
    }
    if !part.fs.supports_rw() {
        return Access::Closed("CranOS cannot write to this kind of disk.");
    }
    if !part.writable_disk {
        return Access::Closed("CranOS only reads disks on USB and SATA.");
    }
    if !part.service_can_run && !part.service_runs {
        return Access::Closed(
            "Changes need the virtualization of an AMD processor. This computer does not offer it.",
        );
    }
    if part.service_runs && !part.service_keeps_inside {
        return Access::Closed(
            "The file service on the boot volume is older than CranOS. Install CranOS again to change files.",
        );
    }
    if let Some(why) = part.closed.or(part.windows) {
        return Access::Closed(why);
    }
    match part.owner {
        "storage_service" if part.rw => Access::Write,
        "storage_service" => Access::Closed(
            "The disk is open for reading only. It needs a check, or the file service on the boot volume is older than CranOS.",
        ),
        "storage_mounting" => Access::Later,
        "unmounting" => Access::Closed("The disk is being ejected."),
        "legacy_cranvol" => {
            Access::Closed("A running program uses this whole partition as its home.")
        }
        _ if part.service_runs => Access::Closed("The file service did not open this disk."),
        _ => Access::Later,
    }
}

/// Reason why nobody can copy from a partition. The service opens some disks for reading only, and
/// such a disk can still be a source.
pub fn closed_source(part: Partition, mounted: bool) -> Option<&'static str> {
    if part.boot {
        Some("Files cannot copy from the volume that starts CranOS.")
    } else if part.service_runs {
        (!mounted)
            .then_some("The file service did not open this disk, so Files cannot copy from it.")
    } else {
        (!part.service_can_run).then_some(
            "A copy needs the virtualization of an AMD processor. This computer does not offer it.",
        )
    }
}

/// Reason for a place that no partition holds, like the memory or the storage of CranOS.
pub fn closed_place(vol: &str) -> &'static str {
    match vol.trim_end_matches(|c: char| c.is_ascii_digit()) {
        "ram" => "These files live in memory. They end with the next start.",
        "data" => "CranOS keeps its own data on this volume, so Files does not change it.",
        "esp" => "CranOS starts from this volume, so Files does not change it.",
        "iso" => "A disc image cannot change.",
        _ => "CranOS cannot write to this disk.",
    }
}

/// Start of the hibernation file of a volume that the service does not hold.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Hiberfile {
    Missing,
    /// Size of the file and its first bytes.
    Found(u64, Vec<u8>),
    /// No reader could open the volume.
    Unknown,
}

/// A volume that CranOS knows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Volume {
    pub name: String,
    pub fs: FsKind,
    pub access: Access,
    /// The service has mounted the volume, for reading or for writing.
    pub mounted: bool,
}

/// True when Windows left open state on its disks. `size` is the size of `hiberfil.sys`.
///
/// ntfs-3g reads the first four bytes and takes `hibr` and `HIBR` for a sleeping Windows. It and the
/// older driver of Linux take a file with less than one page for a second volume of a sleeping
/// Windows. The older driver trusts only a page of zeros. A Windows that woke up writes `wake`, so
/// this test accepts zeros and `wake`. Every other start counts as sleep.
pub fn windows_sleeps(size: u64, start: &[u8]) -> bool {
    let Some(page) = start
        .get(..HIBERFILE_BYTES)
        .filter(|_| size >= HIBERFILE_BYTES as u64)
    else {
        return true;
    };
    !(page[..4].eq_ignore_ascii_case(b"wake") || page.iter().all(|byte| *byte == 0))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum System {
    Linux,
    Windows,
}

/// What a volume holds, as far as the rules need it.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Survey {
    // Installed systems and the folders that are their roots.
    systems: Vec<(System, Place)>,
    windows_names: bool,
    snapshots: bool,
}

impl Survey {
    /// Windows reads this volume, so its rules for names apply.
    pub fn windows_names(&self) -> bool {
        self.windows_names
    }

    /// A folder of this volume can hold a snapshot, which is a file system of its own. The service
    /// does not say where one begins, so nothing deletes a tree there.
    pub fn snapshots(&self) -> bool {
        self.snapshots
    }
}

const fn windows_reads(fs: FsKind) -> bool {
    matches!(fs, FsKind::Ntfs | FsKind::Exfat | FsKind::Vfat)
}

// Folders that can be the root of a Linux system. The other names are subvolumes of Btrfs in the
// installers of Arch and Ubuntu, Debian, and Fedora.
const LINUX_ROOTS: [&str; 4] = ["", "@", "@rootfs", "root"];

// Entries in the root of a Linux system. A person installs programs there with a package manager.
const LINUX_NAMES: [&str; 29] = [
    "bin",
    "boot",
    "dev",
    "efi",
    "etc",
    "gnu",
    "initrd.img",
    "initrd.img.old",
    "lib",
    "lib32",
    "lib64",
    "libx32",
    "nix",
    "opt",
    "ostree",
    "proc",
    "root",
    "run",
    "sbin",
    "snap",
    "swap.img",
    "swapfile",
    "sys",
    "sysroot",
    "tmp",
    "usr",
    "var",
    "vmlinuz",
    "vmlinuz.old",
];

// Entries in the root of a Windows system.
const WINDOWS_NAMES: [&str; 20] = [
    "$SysReset",
    "$WINDOWS.~BT",
    "$WINDOWS.~WS",
    "$WinREAgent",
    "Boot",
    "BOOTNXT",
    "bootmgr",
    "Config.Msi",
    "Documents and Settings",
    "DumpStack.log",
    "DumpStack.log.tmp",
    "EFI",
    "MSOCache",
    "PerfLogs",
    "Program Files",
    "Program Files (Arm)",
    "Program Files (x86)",
    "ProgramData",
    "Windows",
    "Windows.old",
];

// Entries that a file system or Windows keeps in the root of any volume.
const VOLUME_NAMES: [&str; 8] = [
    "$RECYCLE.BIN",
    "hiberfil.sys",
    "lost+found",
    "pagefile.sys",
    "Recovery",
    "RECYCLER",
    "swapfile.sys",
    "System Volume Information",
];

// Folder with the images, the homes and the saved states of the programs.
const PROGRAMS: &str = "cranos";
const HOMES: &str = "homes";
const IMAGES: &str = "images";

// True when CranOS needs this entry to run programs. The kernel can read and write the blocks of an
// image while the service holds the volume, so the image has to stay. The files in the home folder
// of a program are free.
pub(super) fn keeps_programs(place: &Place) -> bool {
    keeps_programs_with_extra(place, None)
}

fn listed(names: &[&str], name: &str) -> bool {
    names.iter().any(|known| known.eq_ignore_ascii_case(name))
}

/// Looks at a volume before a change. An error refuses the change.
pub async fn survey(storage: &impl Storage, vol: &str) -> Result<Survey, Fault> {
    let volumes = storage.volumes();
    let Some(volume) = volumes.iter().find(|volume| volume.name == vol) else {
        return Err(Fault::Refused(closed_place(vol).into()));
    };
    match volume.access {
        Access::Write => {}
        Access::Closed(why) => return Err(Fault::Refused(why.into())),
        Access::Later => {
            return Err(Fault::Refused(
                "The file service has not opened this disk yet.".into(),
            ));
        }
    }
    let disk = Disk(storage);
    // Windows keeps open state for every disk that it reads, not only for its own.
    if windows_reads(volume.fs) {
        for volume in volumes.iter().filter(|volume| volume.fs == FsKind::Ntfs) {
            if disk.windows_sleeps_on(volume).await? {
                return Err(Fault::Refused(WINDOWS_SLEEPS.into()));
            }
        }
    }
    let mut systems = Vec::new();
    let root = Place::root(vol);
    for name in LINUX_ROOTS {
        let sub;
        let base = if name.is_empty() {
            &root
        } else {
            sub = root.child(name);
            &sub
        };
        let etc = base.child("etc");
        if disk.exists(&etc.child("os-release")).await? || disk.exists(&etc.child("fstab")).await? {
            let owned = if name.is_empty() {
                Place::root(vol)
            } else {
                root.child(name)
            };
            systems.push((System::Linux, owned));
        }
    }
    if let Some(windows) = disk.find_folder(&root, "Windows").await?
        && disk.find_folder(&windows, "System32").await?.is_some()
    {
        systems.push((System::Windows, root));
    }
    Ok(Survey {
        systems,
        windows_names: windows_reads(volume.fs),
        snapshots: volume.fs == FsKind::Btrfs,
    })
}

impl<S: Storage> Disk<'_, S> {
    // Finds a folder. Windows ignores the case of its name.
    async fn find_folder(&self, parent: &Place, name: &str) -> Result<Option<Place>, Fault> {
        let entries = self.list(parent).await?;
        Ok(entries
            .iter()
            .find(|entry| entry.is_dir && entry.name.eq_ignore_ascii_case(name))
            .map(|entry| parent.child(&entry.name)))
    }

    async fn windows_sleeps_on(&self, volume: &Volume) -> Result<bool, Fault> {
        if !volume.mounted {
            return match self.0.hiberfile(&volume.name).await {
                Hiberfile::Missing => Ok(false),
                Hiberfile::Found(size, start) => Ok(windows_sleeps(size, &start)),
                Hiberfile::Unknown => {
                    let mut msg = String::with_capacity(78 + volume.name.len());
                    msg.push_str("CranOS cannot read the disk ");
                    msg.push_str(&volume.name);
                    msg.push_str(", so it cannot see whether Windows is shut down.");
                    Err(Fault::Refused(msg))
                }
            };
        }
        let root = Place::root(&volume.name);
        let entries = self.list(&root).await?;
        let Some(entry) = entries
            .iter()
            .find(|entry| entry.name.eq_ignore_ascii_case(HIBERFILE))
        else {
            return Ok(false);
        };
        let start = self.read(&root.child(&entry.name), HIBERFILE_BYTES).await?;
        Ok(windows_sleeps(entry.size, &start))
    }
}

/// A place that a setting names or a running program uses.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Claim {
    pub place: Place,
    /// Name of the program.
    pub label: String,
    /// The program runs now, so everything below the place is in use too.
    pub running: bool,
}

/// Appends all places a program needs directly into `out` after clearing it, avoiding intermediate
/// path strings and `Vec<String>` allocations.
pub fn needs_into<'a>(
    label: &str,
    running: bool,
    image: &str,
    folders: impl IntoIterator<Item = &'a str>,
    vols: &[&str],
    out: &mut Vec<Claim>,
) {
    out.clear();
    let folders = folders.into_iter();
    let trimmed = image.trim();
    let name = trimmed.trim_end_matches(".img");
    let extra_img = if name.contains('/') {
        1
    } else if !name.is_empty() && name.len() + 4 <= crate::vfs_bridge::MAX_VFS_PATH_BYTES {
        vols.len().saturating_mul(2)
    } else {
        0
    };
    out.reserve(folders.size_hint().0.saturating_add(extra_img));
    for path in folders {
        if let Ok(place) = Place::parse(path) {
            out.push(Claim {
                place,
                label: String::from(label),
                running,
            });
        }
    }
    if name.contains('/') {
        if let Ok(place) = Place::parse(trimmed) {
            out.push(Claim {
                place,
                label: String::from(label),
                running,
            });
        }
    } else if !name.is_empty() && name.len() + 4 <= crate::vfs_bridge::MAX_VFS_PATH_BYTES {
        let mut img_buf = [0u8; crate::vfs_bridge::MAX_VFS_PATH_BYTES];
        img_buf[..name.len()].copy_from_slice(name.as_bytes());
        img_buf[name.len()..name.len() + 4].copy_from_slice(b".img");
        if let Ok(img_name) = core::str::from_utf8(&img_buf[..name.len() + 4]) {
            for &vol in vols {
                let direct = Place::with_segments(vol, [PROGRAMS, img_name]);
                if direct.check().is_ok() {
                    out.push(Claim {
                        place: direct,
                        label: String::from(label),
                        running,
                    });
                }
                let nested = Place::with_segments(vol, [PROGRAMS, IMAGES, img_name]);
                if nested.check().is_ok() {
                    out.push(Claim {
                        place: nested,
                        label: String::from(label),
                        running,
                    });
                }
            }
        }
    }
}

/// Returns the places that a program needs. `image` is the path of a disk image, or the name of an
/// image in the folder of the programs on one of the disks `vols`. `folders` holds the home and the
/// folders that the program mounts.
pub fn needs<'a>(
    label: &str,
    running: bool,
    image: &str,
    folders: impl IntoIterator<Item = &'a str>,
    vols: &[&str],
) -> Vec<Claim> {
    let mut claims = Vec::new();
    needs_into(label, running, image, folders, vols, &mut claims);
    claims
}

/// Checks whether a program needs `place` or something below it, writing the refusal reason into
/// `out` and returning `true` when claimed (0 allocations when unclaimed or when `out` capacity fits).
pub fn claimed_into(claims: &[Claim], place: &Place, out: &mut String) -> bool {
    let name = place.name();
    for claim in claims {
        if claim.running && (claim.place.holds(place) || place.holds(&claim.place)) {
            out.clear();
            let need = claim.label.len() + name.len() + 32;
            if out.capacity() < need {
                out.reserve(need - out.capacity());
            }
            out.push_str(&claim.label);
            out.push_str(" runs and uses ");
            out.push_str(name);
            out.push_str(". Close it first.");
            return true;
        }
        if place.holds(&claim.place) {
            out.clear();
            let need = claim.label.len() + name.len() + 34;
            if out.capacity() < need {
                out.reserve(need - out.capacity());
            }
            out.push_str(&claim.label);
            out.push_str(" needs ");
            out.push_str(name);
            out.push_str(". Remove the program first.");
            return true;
        }
    }
    false
}

/// Returns the reason when a program needs `place` or something below it.
pub fn claimed(claims: &[Claim], place: &Place) -> Option<String> {
    let mut out = String::new();
    claimed_into(claims, place, &mut out).then_some(out)
}

/// Zero-allocation check for whether creating an entry inside `folder` is refused, writing any
/// refusal message into `out` when returning `true`.
pub fn refuses_new_into(survey: &Survey, folder: &Place, out: &mut String) -> bool {
    refuses_place_with_extra(survey, folder, Some(names::NEW_FOLDER), out)
        || (keeps_programs_with_extra(folder, Some(names::NEW_FOLDER)) && {
            out.clear();
            out.push_str("CranOS keeps its programs here.");
            true
        })
}

/// Returns the reason when nobody may create an entry in `folder`. A new entry takes nothing away
/// from a program that uses the folder. In the folder with the homes it would count as a home.
pub fn refuses_new(survey: &Survey, folder: &Place) -> Option<String> {
    let mut out = String::new();
    refuses_new_into(survey, folder, &mut out).then_some(out)
}

/// Checks whether renaming, moving, or deleting `place` is refused, writing any reason into `out`
/// with 0 heap allocations on permitted paths and when `out` capacity fits.
pub fn refusal_into(survey: &Survey, claims: &[Claim], place: &Place, out: &mut String) -> bool {
    refuses_place_into(survey, place, out)
        || (keeps_programs(place) && {
            out.clear();
            out.push_str("CranOS keeps its programs here.");
            true
        })
        || claimed_into(claims, place, out)
}

/// Returns the reason when nobody may rename, move or delete the entry at `place`.
pub fn refusal(survey: &Survey, claims: &[Claim], place: &Place) -> Option<String> {
    let mut out = String::new();
    refusal_into(survey, claims, place, &mut out).then_some(out)
}

fn keeps_programs_with_extra(place: &Place, extra: Option<&str>) -> bool {
    let mut names = place.names().chain(extra);
    if !names
        .next()
        .is_some_and(|name| name.eq_ignore_ascii_case(PROGRAMS))
    {
        return false;
    }
    let image = |name: &str| {
        name.len() > 4 && name.as_bytes()[name.len() - 4..].eq_ignore_ascii_case(b".img")
    };
    match (names.next(), names.next(), names.next()) {
        (None, ..) => true,
        (Some(name), None, _) => listed(&[HOMES, IMAGES], name) || image(name),
        (Some(folder), Some(name), None) => {
            folder.eq_ignore_ascii_case(HOMES) || folder.eq_ignore_ascii_case(IMAGES) && image(name)
        }
        _ => false,
    }
}

fn holds_with_extra(a: &Place, extra_a: Option<&str>, b: &Place, extra_b: Option<&str>) -> bool {
    a.vol() == b.vol() && {
        let mut names = b.names().chain(extra_b);
        a.names().chain(extra_a).all(|name| {
            names
                .next()
                .is_some_and(|other| other.eq_ignore_ascii_case(name))
        })
    }
}

fn strip_prefix_next<'a>(
    base: &Place,
    place: &'a Place,
    extra: Option<&'a str>,
) -> Option<Option<&'a str>> {
    if base.vol() != place.vol() {
        return None;
    }
    let mut names = place.names().chain(extra);
    for seg in base.names() {
        if !names
            .next()
            .is_some_and(|other| other.eq_ignore_ascii_case(seg))
        {
            return None;
        }
    }
    Some(names.next())
}

pub(super) fn refuses_place_into(survey: &Survey, place: &Place, out: &mut String) -> bool {
    refuses_place_with_extra(survey, place, None, out)
}

fn refuses_place_with_extra(
    survey: &Survey,
    place: &Place,
    extra: Option<&str>,
    out: &mut String,
) -> bool {
    let name = extra.unwrap_or_else(|| place.name());
    let mut names = place.names().chain(extra);
    let Some(first) = names.next() else {
        out.clear();
        out.reserve(name.len() + 17);
        out.push_str(name);
        out.push_str(" is a whole disk.");
        return true;
    };
    let (second, deeper) = (names.next(), names.next().is_some());
    if first == TRASH {
        out.clear();
        out.push_str("The Trash is not a folder for other files. Use Put Back.");
        return true;
    }
    if listed(&VOLUME_NAMES, first) {
        out.clear();
        out.reserve(first.len() + 21);
        out.push_str(first);
        out.push_str(" belongs to the disk.");
        return true;
    }
    for (system, base) in &survey.systems {
        let holds_system = !base.is_root() && holds_with_extra(place, extra, base, None);
        let entry = strip_prefix_next(base, place, extra).flatten();
        let (known, label): (&[&str], _) = match system {
            System::Linux => (&LINUX_NAMES, "Linux"),
            System::Windows => (&WINDOWS_NAMES, "Windows"),
        };
        if holds_system || entry.is_some_and(|entry| listed(known, entry)) {
            out.clear();
            out.reserve(name.len() + label.len() + 44);
            out.push_str(name);
            out.push_str(" belongs to the installed ");
            out.push_str(label);
            out.push_str(". Change it there.");
            return true;
        }
        let homes: &[&str] = match system {
            System::Linux => &["home", "@home"],
            System::Windows => &["Users"],
        };
        if !deeper && listed(homes, first) {
            out.clear();
            match second {
                None => {
                    out.reserve(first.len() + label.len() + 42);
                    out.push_str(first);
                    out.push_str(" holds the home folders of the installed ");
                    out.push_str(label);
                    out.push('.');
                }
                Some(person) => {
                    out.reserve(person.len() + label.len() + 36);
                    out.push_str(person);
                    out.push_str(" is a home folder of the installed ");
                    out.push_str(label);
                    out.push('.');
                }
            }
            return true;
        }
        // The other subvolumes of an installed system, like its log and its snapshots.
        if *system == System::Linux
            && !base.is_root()
            && first.starts_with('@')
            && !listed(homes, first)
        {
            out.clear();
            out.reserve(first.len() + label.len() + 44);
            out.push_str(first);
            out.push_str(" belongs to the installed ");
            out.push_str(label);
            out.push_str(". Change it there.");
            return true;
        }
    }
    false
}

// Returns the reason when the disk or an installed system needs `place`.
pub(super) fn refuses_place(survey: &Survey, place: &Place) -> Option<String> {
    let mut out = String::new();
    refuses_place_into(survey, place, &mut out).then_some(out)
}
