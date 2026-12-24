//! The folder for the own files of the person: `/<volume>/cranos/user`.
//!
//! It stands beside the images and the homes of the programs. CranOS makes it once and never
//! changes a folder that is there. The person sees it as "Home".

use alloc::{format, string::String, vec::Vec};

use super::{Disk, FOLDER_MODE, Fault, Place, Storage, look};
use crate::storage_service::FsKind;
use crate::vfs_bridge::{STATUS_EEXIST, STATUS_ENOENT, STATUS_ENOTDIR, STATUS_EXDEV};

const CRANOS: &str = "cranos";
const USER: &str = "user";
/// CranOS makes the folder under this name first. So a power cut leaves no half of it.
const UNFINISHED: &str = ".user-new";

/// A place for the files of the person.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Part {
    Home,
    Documents,
    Downloads,
    Pictures,
}

impl Part {
    /// The folders that CranOS makes together with the home folder.
    pub const FOLDERS: [Self; 3] = [Self::Documents, Self::Downloads, Self::Pictures];

    pub const fn name(self) -> &'static str {
        match self {
            Self::Home => "Home",
            Self::Documents => "Documents",
            Self::Downloads => "Downloads",
            Self::Pictures => "Pictures",
        }
    }

    pub fn place(self, vol: &str) -> Place {
        let home = home(vol);
        if self == Self::Home { home } else { home.child(self.name()) }
    }
}

/// The home folder on this volume.
pub fn home(vol: &str) -> Place {
    Place::root(vol).child(CRANOS).child(USER)
}

/// A volume that can hold the home folder.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Candidate {
    pub vol: String,
    /// The identity of the file system. The number of a volume changes with the other disks.
    pub id: Option<String>,
    pub has_folder: bool,
    /// Files can change this volume.
    pub writable: bool,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Choice<'a> {
    /// The folder is there.
    Use(&'a Candidate),
    /// No volume has the folder. CranOS makes it here.
    Make(&'a Candidate),
    /// The volume with the files of the person is not in the computer. CranOS makes no other folder
    /// before the person asks for it.
    Missing,
    /// No volume can hold the folder.
    Nowhere,
}

/// Chooses the volume. `last` is the identity of the volume from the last time. `programs` is the
/// volume where CranOS puts new programs.
///
/// Two disks can have the folder, like an old disk or a copy. The person keeps the folder from the
/// last time, also when another disk is `vol0` now. The other one stays a normal folder.
pub fn choose<'a>(volumes: &'a [Candidate], last: Option<&str>, programs: &str) -> Choice<'a> {
    let with_folder: Vec<&Candidate> = volumes.iter().filter(|volume| volume.has_folder).collect();
    let first = |volumes: &[&'a Candidate]| volumes.iter().find(|volume| volume.vol == "vol0").or(volumes.first()).copied();
    // A copy of a disk has the identity of the first one.
    let known: Vec<&Candidate> = with_folder.iter().copied().filter(|volume| last.is_some() && volume.id.as_deref() == last).collect();
    if let Some(volume) = first(&known).or_else(|| first(&with_folder)) {
        return Choice::Use(volume);
    }
    // The volume of the last time is there, but its folder is gone. The person deleted it elsewhere.
    if last.is_some_and(|last| volumes.iter().all(|volume| volume.id.as_deref() != Some(last))) {
        return Choice::Missing;
    }
    make_on(volumes, programs).map_or(Choice::Nowhere, Choice::Make)
}

/// The volume for a new home folder.
pub fn make_on<'a>(volumes: &'a [Candidate], programs: &str) -> Option<&'a Candidate> {
    let mut writable = volumes.iter().filter(|volume| volume.writable);
    writable.clone().find(|volume| volume.vol == programs).or_else(|| writable.next())
}

/// Finds the identity of a file system. `read` fills the bytes from an offset in the volume.
pub fn identity(fs: FsKind, mut read: impl FnMut(u64, &mut [u8]) -> bool) -> Option<String> {
    let (at, len) = match fs {
        FsKind::Ext4 => (1024 + 104, 16),
        FsKind::Xfs => (32, 16),
        FsKind::Btrfs => (65536 + 32, 16),
        FsKind::F2fs => (1024 + 108, 16),
        FsKind::Exfat => (100, 4),
        FsKind::Vfat => (67, 4),
        FsKind::Ntfs => (72, 8),
        FsKind::Iso9660 | FsKind::Unknown => return None,
    };
    // Some drivers read whole sectors only.
    let mut sector = [0; 512];
    let start = at / 512 * 512;
    if !read(start, &mut sector) {
        return None;
    }
    let id = &sector[(at - start) as usize..][..len];
    if id.iter().all(|byte| *byte == 0) {
        return None;
    }
    Some(id.iter().fold(format!("{}-", fs.label()), |text, byte| format!("{text}{byte:02x}")))
}

/// Returns true when the folder is on this volume.
pub async fn exists(storage: &impl Storage, vol: &str) -> Result<bool, Fault> {
    match Disk(storage).stat(&home(vol)).await {
        Ok(found) => Ok(found.is_dir && !found.is_link()),
        Err(Fault::Status(STATUS_ENOENT | STATUS_ENOTDIR)) => Ok(false),
        Err(fault) => Err(fault),
    }
}

/// Returns a place in the home folder. CranOS makes what is missing and changes nothing else.
pub async fn open(storage: &impl Storage, vol: &str, part: Part) -> Result<Place, String> {
    let (disk, home) = (Disk(storage), home(vol));
    if !disk.is_own_folder(&home).await.map_err(|fault| fault.text("The Home folder"))? {
        // The rules for a sleeping system and for a disk that cannot change.
        look(storage, vol).await?;
        disk.make_home(&home).await.map_err(|fault| fault.text("The Home folder"))?;
    }
    let place = part.place(vol);
    if part != Part::Home && !disk.is_own_folder(&place).await.map_err(|fault| fault.text(part.name()))? {
        look(storage, vol).await?;
        disk.make_own_folder(&place).await.map_err(|fault| fault.text(part.name()))?;
        disk.sync_parent(&place).await.map_err(|fault| fault.text(part.name()))?;
    }
    Ok(place)
}

impl<S: Storage> Disk<'_, S> {
    /// Returns true for a folder and false when nothing has this name. Another entry is an error.
    async fn is_own_folder(&self, place: &Place) -> Result<bool, Fault> {
        match self.stat(place).await {
            Ok(found) if found.is_dir && !found.is_link() => Ok(true),
            Ok(_) => Err(Fault::Refused(format!(
                "CranOS needs the name {} for a folder with your files, but another entry has this name. Give {} another name.",
                place.name(),
                place.shown()
            ))),
            Err(Fault::Status(STATUS_ENOENT)) => Ok(false),
            // A file or a link has the name of a folder above it.
            Err(Fault::Status(STATUS_ENOTDIR | STATUS_EXDEV | super::ELOOP)) => Err(Fault::Refused(format!("{} is not a folder. Give it another name.", place.parent().shown()))),
            Err(fault) => Err(fault),
        }
    }

    async fn make_own_folder(&self, place: &Place) -> Result<(), Fault> {
        match self.make_folder(place, FOLDER_MODE).await {
            Err(Fault::Status(STATUS_EEXIST)) if self.is_own_folder(place).await? => Ok(()),
            result => result,
        }
    }

    async fn make_home(&self, home: &Place) -> Result<(), Fault> {
        let cranos = home.parent();
        self.make_own_folder(&cranos).await?;
        let new = cranos.child(UNFINISHED);
        let mut made = self.fill_home(&new).await;
        if made.is_ok() {
            made = self.rename(&new, home).await;
        }
        if let Err(Fault::Status(status)) = made {
            // A full disk gets its space back. Only empty folders can go away here.
            for part in Part::FOLDERS {
                let _ = self.remove_folder(&new.child(part.name())).await;
            }
            let _ = self.remove_folder(&new).await;
            // Somebody was faster. Its folder counts.
            if status == STATUS_EEXIST && self.is_own_folder(home).await? {
                made = Ok(());
            }
        }
        made?;
        self.sync(&cranos).await
    }

    async fn fill_home(&self, new: &Place) -> Result<(), Fault> {
        self.make_own_folder(new).await?;
        for part in Part::FOLDERS {
            self.make_own_folder(&new.child(part.name())).await?;
        }
        self.sync(new).await
    }
}
