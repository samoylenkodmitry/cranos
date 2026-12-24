//! The Trash of a volume. It follows the Trash specification of freedesktop.org, so a Linux desktop
//! finds the same items.
//!
//! `/.Trash-0/files` holds the items and `/.Trash-0/info` their old paths. Both lie on the volume of
//! the item, so the move is one rename. The old path is on the disk before the rename. A power loss
//! between the two steps leaves the item at its old place.

use alloc::{format, string::String, vec, vec::Vec};

use super::{Disk, Done, Fault, Place, Progress, Seen, Storage, Survey, names, rules};
use crate::vfs_bridge::*;

/// Folder of the Trash in the root of the volume. The number is the Linux user of `storage-service`.
pub const TRASH: &str = ".Trash-0";
const INFO_END: &str = ".trashinfo";
const MAX_INFO_BYTES: usize = 4096;
/// Items whose reason stands in one message.
const MAX_REASONS: usize = 3;

/// Folder with the items in the Trash of a volume.
pub fn trash_files(vol: &str) -> Place {
    Place::root(vol).child(TRASH).child("files")
}

fn trash_info(vol: &str) -> Place {
    Place::root(vol).child(TRASH).child("info")
}

/// Place of the text about one item. The caller keeps the name short enough.
fn info_of(vol: &str, name: &str) -> Place {
    trash_info(vol).child(&format!("{name}{INFO_END}"))
}

fn info_text(place: &Place, date: &str) -> String {
    let mut path = String::new();
    for byte in place.path().trim_start_matches('/').bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~/".contains(&byte) {
            path.push(byte.into());
        } else {
            path.push_str(&format!("%{byte:02X}"));
        }
    }
    format!("[Trash Info]\nPath={path}\nDeletionDate={date}\n")
}

/// Reads the old place. It has to lie on the volume of the Trash.
fn old_place(vol: &str, text: &[u8]) -> Option<Place> {
    let text = core::str::from_utf8(text).ok()?;
    let mut lines = text.lines();
    (lines.next()?.trim() == "[Trash Info]").then_some(())?;
    let coded = lines.find_map(|line| line.strip_prefix("Path="))?.as_bytes();
    let mut path = Vec::new();
    let mut at = 0;
    while let Some(&byte) = coded.get(at) {
        if byte == b'%' {
            let code = core::str::from_utf8(coded.get(at + 1..at + 3)?).ok()?;
            path.push(u8::from_str_radix(code, 16).ok()?);
            at += 3;
        } else {
            path.push(byte);
            at += 1;
        }
    }
    let path = String::from_utf8(path).ok()?;
    let mut place = Place::root(vol);
    for name in path.split('/') {
        if name.is_empty() || name == "." || name == ".." {
            return None;
        }
        place = place.child(name);
    }
    place.check().ok()?;
    Some(place)
}

/// Refuses the old place of an item when the disk or an installed system needs it. A program loses
/// nothing when an item comes back.
fn check_back(survey: &Survey, place: &Place) -> Result<(), Fault> {
    rules::refuses_place(survey, place).map_or(Ok(()), |why| Err(Fault::Refused(why)))
}

pub(super) fn items_text(count: usize) -> String {
    if count == 1 { "1 item".into() } else { format!("{count} items") }
}

impl<S: Storage> Disk<'_, S> {
    /// Creates a folder of the Trash when it is not there.
    async fn need_folder(&self, folder: &Place) -> Result<(), Fault> {
        match self.make_folder(folder, 0o700).await {
            Ok(()) => return self.sync_parent(folder).await,
            Err(Fault::Status(STATUS_EEXIST)) => {}
            Err(fault) => return Err(fault),
        }
        if self.stat(folder).await?.is_dir {
            return Ok(());
        }
        Err(Fault::Refused(format!("The disk has a file or a link at {}, so it cannot have a Trash", folder.path())))
    }

    async fn need_trash(&self, vol: &str) -> Result<(), Fault> {
        for folder in [Place::root(vol).child(TRASH), trash_files(vol), trash_info(vol)] {
            self.need_folder(&folder).await?;
        }
        Ok(())
    }

    /// Moves one item to the Trash for an item that takes its name. The caller did the checks. It also
    /// waits for the disk, because it has to take the item back after an error.
    pub(super) async fn to_trash(&self, place: &Place, date: &str) -> Result<Place, Fault> {
        self.need_trash(place.vol()).await?;
        self.trash_one(place, date).await
    }

    /// Takes an item back that [`Self::to_trash`] moved.
    pub(super) async fn from_trash(&self, kept: &Place, place: &Place) -> Result<(), Fault> {
        self.rename(kept, place).await?;
        self.sync_parent(place).await?;
        self.unlink(&info_of(kept.vol(), kept.name())).await
    }

    pub(super) async fn trash(&self, survey: &Survey, items: &[Seen], date: &str) -> Result<Done, String> {
        let Some(vol) = items.first().map(|item| item.place.vol()) else {
            return Err("Select an item first".into());
        };
        // Every item passes the checks before the first one moves.
        for item in items {
            let checked = async {
                item.place.check()?;
                if item.place.vol() != vol {
                    return Err(Fault::Refused("The items lie on different disks".into()));
                }
                self.check(survey, &item.place)?;
                self.check_seen(item).await
            };
            checked.await.map_err(|fault| fault.text(item.place.name()))?;
        }
        let files = trash_files(vol);
        self.need_trash(vol).await.map_err(|fault| fault.text("The Trash"))?;
        let mut places = Vec::new();
        for item in items {
            let name = item.place.name();
            self.0.progress(Progress { done: places.len() as u64, name: name.into(), ..Progress::default() });
            let moved = async {
                self.stopped()?;
                self.check(survey, &item.place)?;
                let kept = self.trash_one(&item.place, date).await?;
                self.sync_parent(&item.place).await.map(|()| kept)
            };
            match moved.await {
                Ok(place) => places.push(place),
                Err(fault) => return Err(partly(&fault.text(name), places.len(), items.len(), "in the Trash")),
            }
        }
        self.sync(&files).await.map_err(|fault| fault.text("The Trash"))?;
        Ok(Done { message: format!("Moved {} to the Trash", items_text(places.len())), places, ..Done::default() })
    }

    /// Writes the old path, then renames the item. A failed rename takes the text back. The caller
    /// waits for the disk after the rename.
    async fn trash_one(&self, place: &Place, date: &str) -> Result<Place, Fault> {
        let vol = place.vol();
        // The text about the item has a longer name than the item.
        let short = names::shorten(place.name(), 255 - INFO_END.len() - " 9999".len());
        for number in 1..=names::MAX_NUMBER {
            let name = names::numbered(short, number);
            let info = info_of(vol, &name);
            match self.create(&info, 0o600).await {
                Err(Fault::Status(STATUS_EEXIST)) => continue,
                made => made?,
            }
            let target = trash_files(vol).child(&name);
            let moved = async {
                self.write(&info, info_text(place, date).as_bytes()).await?;
                self.sync(&info).await?;
                self.sync_parent(&info).await?;
                self.rename(place, &target).await
            };
            match moved.await {
                Ok(()) => return Ok(target),
                // A lost request can still have moved the item. Its text has to stay then.
                Err(Fault::Lost) => return Err(Fault::Lost),
                Err(fault) => {
                    if !self.exists(place).await? {
                        return Err(fault);
                    }
                    self.unlink(&info).await?;
                    if fault != Fault::Status(STATUS_EEXIST) {
                        return Err(fault);
                    }
                }
            }
        }
        Err(Fault::Refused(format!("The Trash has too many items with the name {}", place.name())))
    }

    pub(super) async fn put_back(&self, survey: &Survey, items: &[Seen]) -> Result<Done, String> {
        let mut places = Vec::new();
        for item in items {
            let name = item.place.name();
            self.0.progress(Progress { done: places.len() as u64, name: name.into(), ..Progress::default() });
            match self.put_back_one(survey, item).await {
                Ok(place) => places.push(place),
                Err(fault) => return Err(partly(&fault.text(name), places.len(), items.len(), "back")),
            }
        }
        let message = match places.as_slice() {
            [] => return Err("Select an item first".into()),
            [place] => format!("Put back {}", place.shown()),
            places => format!("Put back {}", items_text(places.len())),
        };
        Ok(Done { message, places, ..Done::default() })
    }

    async fn put_back_one(&self, survey: &Survey, item: &Seen) -> Result<Place, Fault> {
        self.stopped()?;
        let (from, vol) = (&item.place, item.place.vol());
        if from.parent() != trash_files(vol) {
            return Err(Fault::Refused(format!("{} is not an item of the Trash", from.name())));
        }
        self.check_seen(item).await?;
        let info = info_of(vol, from.name());
        let Some(old) = self.old_place(from).await? else {
            return Err(Fault::Refused(format!("CranOS does not know the old place of {}", from.name())));
        };
        check_back(survey, &old)?;
        // The folder can be gone. Then it comes back empty.
        let mut folder = Place::root(vol);
        let parent = old.parent();
        for name in parent.names() {
            folder = folder.child(name);
            match self.make_folder(&folder, 0o755).await {
                Ok(()) => self.sync_parent(&folder).await?,
                Err(Fault::Status(STATUS_EEXIST)) => {}
                Err(fault) => return Err(fault),
            }
        }
        for number in 1..=names::MAX_NUMBER {
            let to = folder.child(&names::numbered(old.name(), number));
            check_back(survey, &to)?;
            match self.rename(from, &to).await {
                Err(Fault::Status(STATUS_EEXIST)) => continue,
                done => done?,
            }
            self.sync(&folder).await?;
            self.sync_parent(from).await?;
            // The item is back. A text without an item harms nothing.
            let _ = self.unlink(&info).await;
            return Ok(to);
        }
        Err(Fault::Refused(format!("The folder has too many items with the name {}", old.name())))
    }

    /// Place of an item before it came to the Trash.
    async fn old_place(&self, item: &Place) -> Result<Option<Place>, Fault> {
        match self.read(&info_of(item.vol(), item.name()), MAX_INFO_BYTES).await {
            Err(Fault::Status(STATUS_ENOENT)) => Ok(None),
            text => Ok(old_place(item.vol(), &text?)),
        }
    }

    /// Looks at an item of the Trash and at everything below it before the first file goes, so an
    /// item that has to stay stays complete.
    async fn check_delete(&self, item: &Place, is_dir: bool) -> Result<(), Fault> {
        if let Some(why) = rules::claimed(&self.0.claims(), item) {
            return Err(Fault::Refused(why));
        }
        let mut waiting = vec![(item.clone(), self.old_place(item).await?, is_dir)];
        while let Some((place, old, is_dir)) = waiting.pop() {
            self.stopped()?;
            // A Linux desktop can move the folders of the programs to the Trash.
            if old.as_ref().is_some_and(rules::keeps_programs) {
                return Err(Fault::Refused("It holds programs of CranOS. Put it back.".into()));
            }
            place.request_path()?;
            if is_dir {
                let below = self.list(&place).await?.into_iter();
                waiting.extend(below.map(|entry| {
                    (place.child(&entry.name), old.as_ref().map(|old| old.child(&entry.name)), entry.is_dir)
                }));
            }
        }
        Ok(())
    }

    pub(super) async fn empty_trash(&self, survey: &Survey, vol: &str) -> Result<Done, String> {
        if survey.snapshots() {
            return Err("A folder on a Btrfs disk can hold a snapshot, so Files does not delete there.".into());
        }
        let files = trash_files(vol);
        let items = match self.list(&files).await {
            Err(Fault::Status(STATUS_ENOENT)) => Vec::new(),
            items => items.map_err(|fault| fault.text("The Trash"))?,
        };
        let (mut done, mut deleted, mut kept) = (0, 0, Vec::new());
        for item in &items {
            let place = files.child(&item.name);
            let gone = async {
                self.stopped()?;
                self.check_delete(&place, item.is_dir).await?;
                self.delete(&place, item.is_dir, &mut done, true).await?;
                match self.unlink(&info_of(vol, &item.name)).await {
                    Err(Fault::Status(STATUS_ENOENT)) => Ok(()),
                    done => done,
                }
            };
            match gone.await {
                Ok(()) => deleted += 1,
                // This item stays complete. The others can go.
                Err(Fault::Refused(why)) => kept.push(format!("{} stays. {why}", item.name)),
                Err(fault) => return Err(partly(&fault.text(&item.name), deleted, items.len(), "deleted")),
            }
        }
        self.forget_lost_items(vol).await.map_err(|fault| fault.text("The Trash"))?;
        if !kept.is_empty() {
            let more = kept.len().saturating_sub(MAX_REASONS);
            kept.truncate(MAX_REASONS);
            if more > 0 {
                kept.push(format!("And {more} more."));
            }
            return Err(partly(&kept.join(" "), deleted, items.len(), "deleted"));
        }
        Ok(Done { message: "The Trash is empty".into(), ..Done::default() })
    }

    /// Deletes texts whose item never arrived or is back at its old place.
    async fn forget_lost_items(&self, vol: &str) -> Result<(), Fault> {
        let texts = match self.list(&trash_info(vol)).await {
            Err(Fault::Status(STATUS_ENOENT)) => return Ok(()),
            texts => texts?,
        };
        for text in texts {
            let Some(name) = text.name.strip_suffix(INFO_END).filter(|name| !text.is_dir && !name.is_empty()) else { continue };
            if !self.exists(&trash_files(vol).child(name)).await? {
                self.unlink(&trash_info(vol).child(&text.name)).await?;
            }
        }
        self.sync(&trash_files(vol).parent()).await
    }
}

/// Adds what the disk holds now to the text of an error.
pub(super) fn partly(why: &str, done: usize, all: usize, state: &str) -> String {
    if done == 0 || all < 2 { why.into() } else { format!("{why} ({done} of {all} items are {state})") }
}
