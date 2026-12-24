//! What a person can change on a volume.
//!
//! The service writes as the administrator of a Linux system. These rules keep it out of the files
//! of an installed system, out of files in use and off the disks of a Windows that sleeps.

use alloc::{format, string::String, vec::Vec};

use super::{Disk, Fault, Place, Storage, names, trash::TRASH, user};
use crate::sleeping_linux::ASLEEP;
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
    /// The service found the memory of a Linux system that sleeps. It opens each disk for reading.
    pub linux_sleeps: bool,
    /// The volume is on a stick. Its service opens it for reading first. The first change of a person
    /// opens it again.
    pub stick: bool,
    /// Reason why Windows closes this volume.
    pub windows: Option<&'static str>,
}

/// Finds the file system with this label.
pub fn kind_of(label: &str) -> FsKind {
    const KINDS: [FsKind; 8] = [
        FsKind::Ext4, FsKind::Ntfs, FsKind::Btrfs, FsKind::Xfs, FsKind::Exfat, FsKind::Vfat, FsKind::F2fs, FsKind::Iso9660,
    ];
    KINDS.into_iter().find(|kind| kind.label() == label).unwrap_or(FsKind::Unknown)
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
        return Access::Closed("Files does not change Windows disks with NTFS yet. It can read them.");
    }
    if !part.fs.supports_rw() {
        return Access::Closed("CranOS cannot write to this kind of disk.");
    }
    if !part.writable_disk {
        return Access::Closed("CranOS only reads disks on SATA.");
    }
    if !part.service_can_run && !part.service_runs {
        return Access::Closed("Changes need the virtualization of an AMD processor. This computer does not offer it.");
    }
    if part.service_runs && !part.service_keeps_inside {
        return Access::Closed("The file service on the boot volume is older than CranOS. Install CranOS again to change files.");
    }
    // The person knows whether the sleeping system has open files on a stick.
    if part.linux_sleeps && !part.stick {
        return Access::Closed(ASLEEP);
    }
    if let Some(why) = part.windows {
        return Access::Closed(why);
    }
    match part.owner {
        "storage_service" if part.rw => Access::Write,
        "storage_service" if part.stick => Access::Later,
        "storage_service" => Access::Closed("The disk is open for reading only. It needs a check, or the file service on the boot volume is older than CranOS."),
        "storage_mounting" => Access::Later,
        "unmounting" => Access::Closed("The disk is being ejected."),
        "legacy_cranvol" => Access::Closed("A running program uses this whole partition as its home."),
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
        (!mounted).then_some("The file service did not open this disk, so Files cannot copy from it.")
    } else {
        (!part.service_can_run).then_some("A copy needs the virtualization of an AMD processor. This computer does not offer it.")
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
    /// The volume is on a stick that nobody opened. The service looks at it before a change.
    Later,
    /// No reader could open the volume.
    Unknown,
}

/// What matters for a volume on a stick. A system that sleeps on another disk has open files on the
/// stick only when the stick was in the computer at that time. The person knows that.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Stick {
    /// The disk with this volume.
    pub disk: usize,
    /// The person allowed changes.
    pub allowed: bool,
    /// A Linux system sleeps on another disk.
    pub linux_sleeps: bool,
}

/// A volume that CranOS knows.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Volume {
    pub name: String,
    pub fs: FsKind,
    pub access: Access,
    /// The service has mounted the volume, for reading or for writing.
    pub mounted: bool,
    /// Only for an NTFS volume without a mount.
    pub hiberfile: Hiberfile,
    pub stick: Option<Stick>,
}

impl Volume {
    fn is_beside(&self, other: &Self) -> bool {
        matches!((self.stick, other.stick), (Some(this), Some(other)) if this.disk == other.disk)
    }
}

/// The question before the first change on a stick.
fn question(why: &str, when: &str) -> String {
    format!("{why} If this stick was plugged in when {when}, changes can damage its files. Allow changes on this stick?")
}

/// True when Windows left open state on its disks. `size` is the size of `hiberfil.sys`.
///
/// ntfs-3g reads the first four bytes and takes `hibr` and `HIBR` for a sleeping Windows. It and the
/// older driver of Linux take a file with less than one page for a second volume of a sleeping
/// Windows. The older driver trusts only a page of zeros. A Windows that woke up writes `wake`, so
/// this test accepts zeros and `wake`. Every other start counts as sleep.
pub fn windows_sleeps(size: u64, start: &[u8]) -> bool {
    let Some(page) = start.get(..HIBERFILE_BYTES).filter(|_| size >= HIBERFILE_BYTES as u64) else {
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
    /// Installed systems and the folders that are their roots.
    systems: Vec<(System, Place)>,
    windows_names: bool,
    snapshots: bool,
    question: Option<String>,
    /// The home folder of the person is on this volume.
    has_home: bool,
}

impl Survey {
    /// The person has to allow the changes on this stick first. The text asks for it.
    pub fn question(&self) -> Option<&str> {
        self.question.as_deref()
    }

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

/// Folders that can be the root of a Linux system. The other names are subvolumes of Btrfs in the
/// installers of Arch and Ubuntu, Debian, and Fedora.
const LINUX_ROOTS: [&str; 4] = ["", "@", "@rootfs", "root"];

/// Entries in the root of a Linux system. A person installs programs there with a package manager.
const LINUX_NAMES: [&str; 29] = [
    "bin", "boot", "dev", "efi", "etc", "gnu", "initrd.img", "initrd.img.old", "lib", "lib32", "lib64", "libx32", "nix", "opt",
    "ostree", "proc", "root", "run", "sbin", "snap", "swap.img", "swapfile", "sys", "sysroot", "tmp", "usr", "var", "vmlinuz",
    "vmlinuz.old",
];

/// Entries in the root of a Windows system.
const WINDOWS_NAMES: [&str; 20] = [
    "$SysReset", "$WINDOWS.~BT", "$WINDOWS.~WS", "$WinREAgent", "Boot", "BOOTNXT", "bootmgr", "Config.Msi", "Documents and Settings",
    "DumpStack.log", "DumpStack.log.tmp", "EFI", "MSOCache", "PerfLogs", "Program Files", "Program Files (Arm)",
    "Program Files (x86)", "ProgramData", "Windows", "Windows.old",
];

/// Entries that a file system or Windows keeps in the root of any volume.
const VOLUME_NAMES: [&str; 8] = [
    "$RECYCLE.BIN", "hiberfil.sys", "lost+found", "pagefile.sys", "Recovery", "RECYCLER", "swapfile.sys", "System Volume Information",
];

/// Folder with the images, the homes and the saved states of the programs.
const PROGRAMS: &str = "cranos";
const HOMES: &str = "homes";
const IMAGES: &str = "images";

/// True when CranOS needs this entry to run programs. The kernel can read and write the blocks of an
/// image while the service holds the volume, so the image has to stay. The files in the home folder
/// of a program are free.
pub(super) fn keeps_programs(place: &Place) -> bool {
    let mut names = place.names();
    if !names.next().is_some_and(|name| name.eq_ignore_ascii_case(PROGRAMS)) {
        return false;
    }
    let image = |name: &str| name.len() > 4 && name.as_bytes()[name.len() - 4..].eq_ignore_ascii_case(b".img");
    match (names.next(), names.next(), names.next()) {
        (None, ..) => true,
        (Some(name), None, _) => listed(&[HOMES, IMAGES], name) || image(name),
        (Some(folder), Some(name), None) => folder.eq_ignore_ascii_case(HOMES) || folder.eq_ignore_ascii_case(IMAGES) && image(name),
        _ => false,
    }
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
        // The rules only read. The service of a stick opens it for changes after them.
        Access::Later if volume.stick.is_some() && volume.mounted => {}
        Access::Later => return Err(Fault::Refused("The file service has not opened this disk yet.".into())),
    }
    let disk = Disk(storage);
    let mut asks = None;
    // Windows keeps open state for every disk that it reads, not only for its own.
    if windows_reads(volume.fs) {
        for other in volumes.iter().filter(|other| other.fs == FsKind::Ntfs) {
            match volume.stick {
                Some(Stick { allowed: true, .. }) if !volume.is_beside(other) => {}
                Some(_) if !volume.is_beside(other) => {
                    asks = match disk.windows_sleeps_on(other).await {
                        Ok(false) => asks,
                        Ok(true) => Some(question("Windows on this computer is asleep.", "Windows shut down")),
                        Err(Fault::Refused(_)) => asks.or_else(|| {
                            Some(question("CranOS cannot see whether Windows on this computer is asleep.", "Windows shut down"))
                        }),
                        Err(fault) => return Err(fault),
                    };
                }
                _ if disk.windows_sleeps_on(other).await? => return Err(Fault::Refused(WINDOWS_SLEEPS.into())),
                _ => {}
            }
        }
    }
    if volume.stick.is_some_and(|stick| stick.linux_sleeps && !stick.allowed) {
        asks.get_or_insert_with(|| question("Linux on this computer is asleep.", "Linux went to sleep"));
    }
    let mut systems = Vec::new();
    let root = Place::root(vol);
    for name in LINUX_ROOTS {
        let base = if name.is_empty() { root.clone() } else { root.child(name) };
        let etc = base.child("etc");
        if disk.exists(&etc.child("os-release")).await? || disk.exists(&etc.child("fstab")).await? {
            systems.push((System::Linux, base));
        }
    }
    if let Some(windows) = disk.find_folder(&root, "Windows").await?
        && disk.find_folder(&windows, "System32").await?.is_some()
    {
        systems.push((System::Windows, root));
    }
    let has_home = user::exists(storage, vol).await?;
    Ok(Survey { systems, windows_names: windows_reads(volume.fs), snapshots: volume.fs == FsKind::Btrfs, question: asks, has_home })
}

impl<S: Storage> Disk<'_, S> {
    /// Finds a folder. Windows ignores the case of its name.
    async fn find_folder(&self, parent: &Place, name: &str) -> Result<Option<Place>, Fault> {
        let entries = self.list(parent).await?;
        Ok(entries.iter().find(|entry| entry.is_dir && entry.name.eq_ignore_ascii_case(name)).map(|entry| parent.child(&entry.name)))
    }

    async fn windows_sleeps_on(&self, volume: &Volume) -> Result<bool, Fault> {
        if !volume.mounted {
            return match &volume.hiberfile {
                Hiberfile::Missing | Hiberfile::Later => Ok(false),
                Hiberfile::Found(size, start) => Ok(windows_sleeps(*size, start)),
                Hiberfile::Unknown => Err(Fault::Refused(format!(
                    "CranOS cannot read the disk {}, so it cannot see whether Windows is shut down.",
                    volume.name
                ))),
            };
        }
        let root = Place::root(&volume.name);
        let entries = self.list(&root).await?;
        let Some(entry) = entries.iter().find(|entry| entry.name.eq_ignore_ascii_case(HIBERFILE)) else {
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

/// Returns the places that a program needs. `image` is the path of a disk image, or the name of an
/// image in the folder of the programs on one of the disks `vols`. `folders` holds the home and the
/// folders that the program mounts.
pub fn needs<'a>(label: &str, running: bool, image: &str, folders: impl IntoIterator<Item = &'a str>, vols: &[&str]) -> Vec<Claim> {
    let mut paths: Vec<String> = folders.into_iter().map(String::from).collect();
    let name = image.trim().trim_end_matches(".img");
    if name.contains('/') {
        paths.push(image.trim().into());
    } else if !name.is_empty() {
        for vol in vols {
            paths.push(format!("/{vol}/{PROGRAMS}/{name}.img"));
            paths.push(format!("/{vol}/{PROGRAMS}/images/{name}.img"));
        }
    }
    paths.iter().filter_map(|path| Place::parse(path).ok()).map(|place| Claim { place, label: label.into(), running }).collect()
}

/// Returns the reason when a program needs `place` or something below it.
pub fn claimed(claims: &[Claim], place: &Place) -> Option<String> {
    let name = place.name();
    claims.iter().find_map(|claim| {
        if claim.running && (claim.place.holds(place) || place.holds(&claim.place)) {
            return Some(format!("{} runs and uses {name}. Close it first.", claim.label));
        }
        place.holds(&claim.place).then(|| format!("{} needs {name}. Remove the program first.", claim.label))
    })
}

/// Returns the reason when nobody may create an entry in `folder`. A new entry takes nothing away
/// from a program that uses the folder. In the folder with the homes it would count as a home.
pub fn refuses_new(survey: &Survey, folder: &Place) -> Option<String> {
    refusal(survey, &[], &folder.child(names::NEW_FOLDER))
}

/// Returns the reason when nobody may rename, move or delete the entry at `place`.
pub fn refusal(survey: &Survey, claims: &[Claim], place: &Place) -> Option<String> {
    refuses_place(survey, place)
        .or_else(|| {
            let is_home = survey.has_home && user::home(place.vol()) == *place;
            is_home.then(|| "This is your Home folder. CranOS needs it at this place. You can change everything in it.".into())
        })
        .or_else(|| keeps_programs(place).then(|| "CranOS keeps its programs here.".into()))
        .or_else(|| claimed(claims, place))
}

/// Returns the reason when the disk or an installed system needs `place`.
pub(super) fn refuses_place(survey: &Survey, place: &Place) -> Option<String> {
    let name = place.name();
    let mut names = place.names();
    let Some(first) = names.next() else {
        return Some(format!("{name} is a whole disk."));
    };
    let (second, deeper) = (names.next(), names.next().is_some());
    if first == TRASH {
        return Some("The Trash is not a folder for other files. Use Put Back.".into());
    }
    if listed(&VOLUME_NAMES, first) {
        return Some(format!("{first} belongs to the disk."));
    }
    for (system, base) in &survey.systems {
        let holds_system = !base.is_root() && place.holds(base);
        let entry = if base.holds(place) { place.names().nth(base.names().count()) } else { None };
        let (known, label): (&[&str], _) = match system {
            System::Linux => (&LINUX_NAMES, "Linux"),
            System::Windows => (&WINDOWS_NAMES, "Windows"),
        };
        if holds_system || entry.is_some_and(|entry| listed(known, entry)) {
            return Some(format!("{name} belongs to the installed {label}. Change it there."));
        }
        let homes: &[&str] = match system {
            System::Linux => &["home", "@home"],
            System::Windows => &["Users"],
        };
        if !deeper && listed(homes, first) {
            return Some(match second {
                None => format!("{first} holds the home folders of the installed {label}."),
                Some(person) => format!("{person} is a home folder of the installed {label}."),
            });
        }
        // The other subvolumes of an installed system, like its log and its snapshots.
        if *system == System::Linux && !base.is_root() && first.starts_with('@') && !listed(homes, first) {
            return Some(format!("{first} belongs to the installed {label}. Change it there."));
        }
    }
    None
}
