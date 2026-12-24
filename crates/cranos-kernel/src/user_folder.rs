//! The Home folder of the person on the disks of this computer. `cranos_runtime::file_ops::user` has
//! the rules. [`place`] is the one function for each part of CranOS that saves a file for the person.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::file_ops::Place;
use cranos_runtime::file_ops::rules::Access;
use cranos_runtime::file_ops::user::{self, Candidate, Choice, Part};
use cranos_runtime::sticks::is_stick;
use cranos_runtime::storage_service::FsKind;

use crate::file_ops::{self, Live};
use crate::read_later::read_later;
use crate::storage_bridge as bridge;
use crate::sync::SpinMutex;

/// Why the person has no Home folder now.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Absent {
    pub text: String,
    /// What the person can do.
    pub detail: String,
    /// CranOS makes a new folder when the person asks for it.
    pub can_make: bool,
}

impl Absent {
    fn new(text: &str, detail: String) -> Self {
        Self { text: text.into(), detail, can_make: false }
    }
}

/// The Home folder of this session.
static HOME: SpinMutex<Option<Place>> = SpinMutex::new(None);

/// The Home folder, when somebody opened it already.
pub fn known() -> Option<Place> {
    HOME.lock().clone()
}

/// Returns a folder of the person, like the documents or the pictures. CranOS makes it at the first
/// use and changes nothing that is there.
pub async fn place(part: Part) -> Result<Place, Absent> {
    find(part, false).await
}

/// Like [`place`]. With `make_new` the person wants a new folder, although the disk with the old one
/// is not there.
pub async fn find(part: Part, make_new: bool) -> Result<Place, Absent> {
    if let Some(home) = known() {
        if part == Part::Home {
            return Ok(home);
        }
        return open(home.vol(), part).await;
    }
    if part == Part::Home
        && let Some(home) = look().await
    {
        return Ok(home);
    }
    let vol = choose(make_new).await?;
    open(&vol, part).await
}

async fn open(vol: &str, part: Part) -> Result<Place, Absent> {
    bridge::ensure_ready_for(vol).await.map_err(no_service)?;
    let place = user::open(&Live::new(false), vol, part)
        .await
        .map_err(|why| Absent::new("CranOS cannot open your Home folder.", why))?;
    *HOME.lock() = Some(user::home(vol));
    Ok(place)
}

fn no_service(why: String) -> Absent {
    Absent::new("CranOS cannot open your Home folder.", format!("The file service did not start: {why}"))
}

/// Looks for the folder from the last time without the file service. This needs a few reads.
pub async fn look() -> Option<Place> {
    let last = crate::system_config::user_volume()?;
    let found = read_later(|| {
        let has_folder = |vol: &str| crate::ext4::list_dir(&user::home(vol).shown()).is_ok();
        let volumes: Vec<Candidate> = (0..crate::ext4::volume_count())
            .map(|index| format!("vol{index}"))
            .filter(|vol| has_folder(vol))
            .map(|vol| Candidate { id: identity(&vol), has_folder: true, writable: false, vol })
            .collect();
        match user::choose(&volumes, Some(&last), "") {
            Choice::Use(found) if found.id.as_ref() == Some(&last) => Some(user::home(&found.vol)),
            _ => None,
        }
    })
    .await?;
    *HOME.lock() = Some(found.clone());
    Some(found)
}

/// The identity of a volume in the computer.
fn identity(vol: &str) -> Option<String> {
    let (part, _) = bridge::vol_file_map(vol)?;
    user::identity(part.fs_kind, |at, bytes| crate::block::read_bytes(part.disk_idx, part.byte_start + at, bytes).is_ok())
}

/// Chooses the volume with the help of the file service. It keeps the choice for the next time.
async fn choose(make_new: bool) -> Result<String, Absent> {
    if inside().is_empty() {
        return Err(Absent::new(
            "This computer has no disk for your own files.",
            "CranOS keeps your files on a disk with a Linux file system, like ext4. Add a disk with such a file system and start CranOS again.".into(),
        ));
    }
    bridge::ensure_service_ready().await.map_err(no_service)?;
    let volumes = candidates().await;
    let last = crate::system_config::user_volume();
    let programs = crate::app_installer::preferred_native_home_vol();
    let choice = match user::choose(&volumes, last.as_deref(), &programs) {
        Choice::Missing if make_new => user::make_on(&volumes, &programs).map_or(Choice::Nowhere, Choice::Make),
        choice => choice,
    };
    let (volume, is_new) = match choice {
        Choice::Use(volume) => (volume, false),
        Choice::Make(volume) => (volume, true),
        Choice::Missing => {
            return Err(Absent {
                text: "The disk with your Home folder is not there.".into(),
                detail: "Connect the disk and start CranOS again. A new Home folder on another disk is empty.".into(),
                can_make: true,
            });
        }
        Choice::Nowhere => {
            let why = inside().iter().find_map(|vol| file_ops::closed(vol)).unwrap_or_default();
            return Err(Absent::new("CranOS cannot make a folder for your files on the disks of this computer.", why));
        }
    };
    // Another folder can stand in for a disk that is away. The disk from the last time counts again
    // when it comes back.
    let is_back = last.as_ref().is_none_or(|last| volumes.iter().any(|volume| volume.id.as_ref() == Some(last)));
    if (is_new || is_back) && volume.id != last {
        // The folder has to be there before the settings name its volume.
        open(&volume.vol, Part::Home).await?;
        let id = volume.id.clone();
        if let Err(why) = crate::system_config::update_and_save(|config| {
            config.user_volume = id;
            Ok(())
        }) {
            crate::kprintln!("[files] the settings do not name the volume of the person: {why}");
        }
    }
    Ok(volume.vol.clone())
}

/// The volumes of the disks in the computer, without the boot partition.
fn inside() -> Vec<String> {
    bridge::partitions().into_iter().filter(|part| !part.esp && !is_stick(&part.vol)).map(|part| part.vol).collect()
}

/// The volumes that the service opened. A volume that did not open counts as a disk that is away, so
/// CranOS makes no second folder for the person.
async fn candidates() -> Vec<Candidate> {
    let live = Live::new(false);
    let inside = inside();
    let mut found = Vec::new();
    for volume in file_ops::volumes(false).into_iter().filter(|volume| volume.mounted && inside.contains(&volume.name)) {
        let Ok(has_folder) = user::exists(&live, &volume.name).await else { continue };
        let id = read_later(|| identity(&volume.name)).await;
        // A Windows disk belongs to Windows, so CranOS makes no folder there by itself.
        let writable = volume.access == Access::Write && volume.fs != FsKind::Ntfs;
        found.push(Candidate { vol: volume.name, id, has_folder, writable });
    }
    found
}
