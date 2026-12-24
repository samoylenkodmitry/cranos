//! Copies and moves of items into another folder.
//!
//! A copy grows under a hidden name in the target folder. It gets its final name when the disk holds
//! all of it, so nobody finds a half file under that name. A move to another disk deletes the old
//! items after that. It deletes only what the copy holds: a file that changed or is new stays.

use alloc::{format, string::String, vec, vec::Vec};

use super::{Disk, Done, Fault, Place, Progress, Seen, Stat, Storage, Survey, names, trash};
use crate::vfs_bridge::*;

/// Start of the name of a copy that is not complete.
pub const PART: &str = ".cran-copy-";
const MAX_PARTS: u32 = 99;

/// True for the name of a copy that is not complete. Such an item stays after a power cut.
pub fn is_unfinished(name: &str) -> bool {
    let number = name.strip_prefix(PART).and_then(|number| number.parse().ok());
    number.is_some_and(|number| (1..=MAX_PARTS).contains(&number))
}

/// Adds a sentence to the text of a fault.
fn add(why: &str, more: &str) -> String {
    format!("{}. {more}", why.trim_end_matches('.'))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Way {
    Copy,
    Move,
}

/// What to do with an item whose name the target folder has already.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Clash {
    /// The new item gets a number.
    KeepBoth,
    /// The old item of the target folder goes to the Trash.
    Replace,
    Skip,
}

/// Everything that one transfer needs to know.
pub(super) struct Transfer<'a> {
    pub items: &'a [Seen],
    pub to: &'a Place,
    pub way: Way,
    pub clash: Option<Clash>,
    pub date: &'a str,
}

/// An entry that the copy holds: its path below the item, and the facts from the time of the copy.
struct Copied {
    path: String,
    stat: Stat,
}

/// State of the work on all items.
struct Work {
    way: Way,
    windows: bool,
    progress: Progress,
    copied: Vec<Copied>,
    /// Links that the target disk cannot hold.
    links_left: u64,
    /// Files that a program wrote during their copy.
    changed: Vec<String>,
}

/// One folder on the way through a tree.
struct Level {
    from: Place,
    to: Place,
    stat: Stat,
    entries: vec::IntoIter<VfsDirEntry>,
}

fn same_name(windows: bool, a: &str, b: &str) -> bool {
    if windows { a.to_lowercase() == b.to_lowercase() } else { a == b }
}

impl Transfer<'_> {
    /// The entry of the target folder that has the name of this item already.
    fn taken(&self, here: &[VfsDirEntry], windows: bool, item: &Seen) -> Option<Place> {
        // A copy into the folder of the item is a second item, so it has no question.
        let twin = self.way == Way::Copy && item.place.parent() == *self.to;
        let entry = here.iter().find(|entry| same_name(windows, &entry.name, item.place.name()));
        entry.filter(|_| !twin).map(|entry| self.to.child(&entry.name))
    }
}

impl<S: Storage> Disk<'_, S> {
    pub(super) async fn transfer(&self, survey: &Survey, job: &Transfer<'_>) -> Result<Done, String> {
        let Some(first) = job.items.first() else { return Err("Select an item first".into()) };
        let source = match job.way {
            _ if first.place.vol() == job.to.vol() => survey.clone(),
            Way::Move => super::look(self.0, first.place.vol()).await?,
            // A copy only reads, so the disk of the source can be closed for changes.
            Way::Copy if self.0.volumes().iter().any(|volume| volume.name == first.place.vol() && volume.mounted) => Survey::default(),
            Way::Copy => return Err("CranOS can copy only from a disk that the file service reads.".into()),
        };
        if let Some(done) = super::ask(&source, first.place.vol()) {
            return Ok(done);
        }
        // The window has its own names for the disks.
        let folder = if job.to.is_root() { "The disk" } else { job.to.name() };
        let (here, bytes) = self.check_transfer(survey, &source, job).await.map_err(|fault| fault.text(folder))?;
        let windows = survey.windows_names();
        let taken = |item: &Seen| job.taken(&here, windows, item);
        let asks: Vec<String> = job.items.iter().filter(|item| taken(item).is_some()).map(|item| item.place.name().into()).collect();
        if job.clash.is_none() && !asks.is_empty() {
            let message = match asks.as_slice() {
                [name] => format!("{} has an item with the name {name} already", folder),
                names => format!("{} has items with {} of these names already", folder, names.len()),
            };
            return Ok(Done { message, asks, ..Done::default() });
        }

        let progress = Progress { all: bytes, ..Progress::default() };
        let mut work = Work { way: job.way, windows, progress, copied: Vec::new(), links_left: 0, changed: Vec::new() };
        let (mut places, mut skipped) = (Vec::new(), 0);
        for item in job.items {
            let old = taken(item);
            if old.is_some() && job.clash == Some(Clash::Skip) {
                skipped += 1;
                continue;
            }
            let old = old.filter(|_| job.clash == Some(Clash::Replace));
            match self.transfer_one(survey, &source, job, item, old, &mut work).await {
                Ok(place) => places.push(place),
                Err(fault) => {
                    let done = if job.way == Way::Copy { "copied" } else { "moved" };
                    return Err(trash::partly(&fault.text(item.place.name()), places.len(), job.items.len(), done));
                }
            }
        }
        let done = if job.way == Way::Copy { "Copied" } else { "Moved" };
        let mut message = format!("{done} {}", trash::items_text(places.len()));
        if !job.to.is_root() {
            message.push_str(&format!(" to {folder}"));
        }
        if skipped > 0 {
            message.push_str(&format!(". Left out {}", trash::items_text(skipped)));
        }
        if work.links_left > 0 {
            message.push_str(&format!(". This disk cannot hold links, so {} of them stayed behind", work.links_left));
        }
        match work.changed.as_slice() {
            [] => {}
            [name] => message.push_str(&format!(". {name} changed during the copy, so its copy can be incomplete")),
            names => message.push_str(&format!(". {} files changed during the copy, so their copies can be incomplete", names.len())),
        }
        Ok(Done { message, places, ..Done::default() })
    }

    /// Checks everything before the first write. Returns the entries of the target folder and the
    /// number of bytes that the copy needs.
    async fn check_transfer(&self, survey: &Survey, source: &Survey, job: &Transfer<'_>) -> Result<(Vec<VfsDirEntry>, u64), Fault> {
        let vol = job.items[0].place.vol();
        self.check_new(survey, &job.to.child(names::NEW_FOLDER))?;
        let here = self.list(job.to).await?;
        let mut bytes = 0;
        for item in job.items {
            let (place, name) = (&item.place, item.place.name());
            place.check()?;
            if place.vol() != vol {
                return Err(Fault::Refused("The items lie on different disks".into()));
            }
            if place.is_root() {
                return Err(Fault::Refused(format!("{name} is a whole disk.")));
            }
            if place.holds(job.to) {
                return Err(Fault::Refused(format!("{name} cannot go into itself")));
            }
            if job.way == Way::Move {
                if place.parent() == *job.to {
                    return Err(Fault::Refused(format!("{name} is in this folder already")));
                }
                self.check(source, place)?;
                if vol != job.to.vol() {
                    self.check_snapshots(source, place).await?;
                }
            }
            check_name(survey.windows_names(), name)?;
            self.check_new(survey, &job.to.child(name))?;
            self.check_seen(item).await?;
            let skipped = job.clash == Some(Clash::Skip) && job.taken(&here, survey.windows_names(), item).is_some();
            if !skipped && (job.way == Way::Copy || vol != job.to.vol()) {
                bytes += self.measure(place).await?;
            }
        }
        let free = self.free(job.to).await?;
        if bytes > free {
            return Err(Fault::Refused(format!("The disk has too little space. It needs {} MB more.", (bytes - free).div_ceil(1_000_000))));
        }
        Ok((here, bytes))
    }

    /// The delete after a copy must not go into another file system below the folder.
    async fn check_snapshots(&self, source: &Survey, place: &Place) -> Result<(), Fault> {
        if source.snapshots() && self.stat(place).await?.is_dir {
            return Err(Fault::Refused("A folder on a Btrfs disk can hold a snapshot, so Files does not delete it after a copy. Copy it instead.".into()));
        }
        Ok(())
    }

    /// Adds the sizes of all files below a place.
    async fn measure(&self, top: &Place) -> Result<u64, Fault> {
        let stat = self.stat(top).await?;
        if !stat.is_dir {
            return Ok(stat.size);
        }
        let (mut bytes, mut folders) = (0, vec![top.clone()]);
        while let Some(folder) = folders.pop() {
            self.stopped()?;
            for entry in self.list(&folder).await? {
                if entry.is_dir {
                    folders.push(folder.child(&entry.name));
                } else {
                    bytes += entry.size;
                }
            }
        }
        Ok(bytes)
    }

    /// Free bytes of the volume of a place.
    async fn free(&self, place: &Place) -> Result<u64, Fault> {
        let reply = self.send(place, false, OP_STATFS, (0, 0, 0), &[]).await?.payload;
        let number = |at: usize| reply.get(at..at + 8).map(|part| u64::from_le_bytes(part.try_into().unwrap_or_default()));
        match (number(16), number(40)) {
            (Some(blocks), Some(size)) => Ok(blocks.saturating_mul(size)),
            _ => Err(Fault::Status(STATUS_EIO)),
        }
    }

    async fn transfer_one(
        &self,
        survey: &Survey,
        source: &Survey,
        job: &Transfer<'_>,
        item: &Seen,
        old: Option<Place>,
        work: &mut Work,
    ) -> Result<Place, Fault> {
        let from = &item.place;
        self.stopped()?;
        if let Some(old) = &old {
            self.check(survey, old)?;
            if old.holds(from) {
                return Err(Fault::Refused(format!("{} lies inside the item that it replaces", from.name())));
            }
        }
        if job.way == Way::Move {
            self.check(source, from)?;
            if from.vol() == job.to.vol() {
                match self.give_name(survey, from, job, item, old.as_ref()).await {
                    // Two parts of one volume can be file systems of their own, like in Btrfs.
                    Err(Fault::Status(STATUS_EXDEV)) => self.check_snapshots(source, from).await?,
                    Ok(place) => {
                        self.sync_parent(from).await?;
                        return Ok(place);
                    }
                    Err(fault) => return Err(fault),
                }
            }
        }
        work.copied.clear();
        let part = self.free_part(job).await?;
        let copied = async {
            self.copy_tree(from, &part, work).await?;
            self.sync(job.to).await?;
            self.give_name(survey, &part, job, item, old.as_ref()).await
        };
        let place = match copied.await {
            Ok(place) => place,
            // Nobody knows what the disk holds. The next copy into this folder removes the rest.
            Err(Fault::Lost) => return Err(Fault::Lost),
            Err(fault) => {
                if self.forget_part(&part).await {
                    return Err(fault);
                }
                let rest = format!("The folder has the unfinished copy {} now.", part.name());
                return Err(Fault::Refused(add(&fault.text(from.name()), &rest)));
            }
        };
        if job.way == Way::Move {
            let gone = async {
                self.check(source, from)?;
                self.delete_copied(from, &work.copied).await
            };
            if let Err(fault) = gone.await {
                let rest = "The new item is complete. CranOS did not delete all of the old one.";
                return Err(Fault::Refused(add(&fault.text(from.name()), rest)));
            }
        }
        Ok(place)
    }

    /// Finds a free name for a copy that is not complete, and removes the rest of an older one.
    async fn free_part(&self, job: &Transfer<'_>) -> Result<Place, Fault> {
        for number in 1..=MAX_PARTS {
            let part = job.to.child(&format!("{PART}{number}"));
            part.check()?;
            // A person can save a file out of an old copy.
            if job.items.iter().any(|item| part.holds(&item.place)) {
                continue;
            }
            self.forget_part(&part).await;
            if !self.exists(&part).await? {
                return Ok(part);
            }
        }
        Err(Fault::Refused("The folder has too many rests of old copies".into()))
    }

    /// Deletes a copy that is not complete. Returns false when a rest of it can be on the disk.
    async fn forget_part(&self, part: &Place) -> bool {
        match self.stat(part).await {
            Ok(stat) => self.delete(part, stat.is_dir, &mut 0, false).await.is_ok(),
            Err(fault) => matches!(fault, Fault::Status(STATUS_ENOENT)),
        }
    }

    /// Gives an item its name in the target folder. `old` goes to the Trash first. It comes back when
    /// the new item cannot take its name.
    async fn give_name(&self, survey: &Survey, from: &Place, job: &Transfer<'_>, item: &Seen, old: Option<&Place>) -> Result<Place, Fault> {
        let name = item.place.name();
        if let Some(old) = old {
            let kept = self.to_trash(old, job.date).await?;
            let to = job.to.child(name);
            let named = async {
                self.sync_parent(&kept).await?;
                self.rename(from, &to).await
            };
            return match named.await {
                Ok(()) => self.sync(job.to).await.map(|()| to),
                Err(Fault::Lost) => Err(Fault::Lost),
                Err(fault) => match self.from_trash(&kept, old).await {
                    Ok(()) => Err(fault),
                    Err(_) => Err(Fault::Refused(add(&fault.text(name), "The old item is in the Trash now."))),
                },
            };
        }
        let number_it = job.clash == Some(Clash::KeepBoth) || item.place.parent() == *job.to;
        for number in 1..=names::MAX_NUMBER {
            let to = job.to.child(&names::numbered(name, number));
            to.check()?;
            self.check_new(survey, &to)?;
            match self.rename(from, &to).await {
                Err(Fault::Status(STATUS_EEXIST)) if number_it => {}
                Err(fault) => return Err(fault),
                Ok(()) => return self.sync(job.to).await.map(|()| to),
            }
        }
        Err(Fault::Refused(format!("The folder has too many items with the name {name}")))
    }

    /// Copies an entry and everything below it. A link is copied as a link.
    async fn copy_tree(&self, from: &Place, to: &Place, work: &mut Work) -> Result<(), Fault> {
        let mut levels: Vec<Level> = Vec::new();
        let top = from.path().len();
        let mut next = Some((from.clone(), to.clone()));
        loop {
            if let Some((from, to)) = next.take() {
                self.stopped()?;
                from.check_secret()?;
                let stat = self.stat(&from).await?;
                if stat.is_dir {
                    self.make_folder(&to, 0o700 | stat.mode & 0o777).await?;
                    let entries = self.list(&from).await?.into_iter();
                    levels.push(Level { from, to, stat, entries });
                } else {
                    work.progress.name = from.name().into();
                    self.0.progress(work.progress.clone());
                    if self.copy_entry(&from, &to, &stat, work).await? {
                        work.copied.push(Copied { path: from.path()[top..].into(), stat });
                    }
                }
            }
            let Some(level) = levels.last_mut() else { return Ok(()) };
            if let Some(entry) = level.entries.next() {
                check_name(work.windows, &entry.name)?;
                next = Some((level.from.child(&entry.name), level.to.child(&entry.name)));
                continue;
            }
            // The disk holds all entries of this folder before the folder counts as copied.
            let Some(level) = levels.pop() else { return Ok(()) };
            self.keep_facts(&level.to, &level.stat).await?;
            self.sync(&level.to).await?;
            work.copied.push(Copied { path: level.from.path()[top..].into(), stat: level.stat });
            work.progress.done += 1;
        }
    }

    /// Copies a file or a link. Returns false when the target disk cannot hold a link.
    async fn copy_entry(&self, from: &Place, to: &Place, stat: &Stat, work: &mut Work) -> Result<bool, Fault> {
        // EPERM, EOPNOTSUPP and ENOSYS.
        const NO_LINKS: [i16; 3] = [STATUS_EPERM, -95, -38];
        let path_len = to.request_path()?.0.len();
        if stat.is_link() {
            let target = self.send(from, false, OP_READLINK, (0, 0, 0), &[]).await?.payload;
            return match self.send(to, true, OP_SYMLINK, (0, 0, path_len as u32), &target).await {
                Ok(_) => Ok(true),
                Err(Fault::Status(status)) if NO_LINKS.contains(&status) && work.way == Way::Copy => {
                    work.links_left += 1;
                    Ok(false)
                }
                Err(Fault::Status(status)) if NO_LINKS.contains(&status) => {
                    Err(Fault::Refused(format!("{} is a link. The other disk cannot hold links.", from.name())))
                }
                Err(fault) => Err(fault),
            };
        }
        if !stat.is_file() {
            return Err(Fault::Refused(format!("{} is no ordinary file", from.name())));
        }
        self.create(to, stat.mode & 0o777).await?;
        let mut at = 0;
        loop {
            self.stopped()?;
            let part = self.read_at(from, at, MAX_VFS_BULK_PAYLOAD_BYTES - path_len).await?;
            if part.is_empty() {
                break;
            }
            self.write_at(to, at, &part).await?;
            at += part.len() as u64;
            work.progress.bytes += part.len() as u64;
            self.0.progress(work.progress.clone());
        }
        if at != stat.size || !self.stat(from).await?.same_file(stat) {
            if work.way == Way::Move {
                return Err(Fault::Refused(format!("{} changed during the move", from.name())));
            }
            work.changed.push(from.name().into());
        }
        self.keep_facts(to, stat).await?;
        self.sync(to).await?;
        work.progress.done += 1;
        Ok(true)
    }

    /// Gives a copy the permissions and the time of its source. A new entry has fewer permissions,
    /// because the service has a umask. Some file systems refuse both, and that loses no data.
    async fn keep_facts(&self, to: &Place, stat: &Stat) -> Result<(), Fault> {
        for (op, args) in [(OP_CHMOD, (0, stat.mode & 0o777, 0)), (OP_UTIMENS, (stat.mtime.into(), 0, 0))] {
            match self.send(to, true, op, args, &[]).await {
                Ok(_) | Err(Fault::Status(_)) => {}
                Err(fault) => return Err(fault),
            }
        }
        Ok(())
    }

    /// Deletes the source of a move. The first entry that differs from its copy ends the work.
    async fn delete_copied(&self, top: &Place, copied: &[Copied]) -> Result<(), Fault> {
        for entry in copied {
            let place = if entry.path.is_empty() { top.clone() } else { top.child(entry.path.trim_start_matches('/')) };
            if entry.stat.is_dir {
                // A folder with a new entry stays.
                self.remove_folder(&place).await?;
                continue;
            }
            if !self.stat(&place).await?.same_file(&entry.stat) {
                return Err(Fault::Refused(format!("{} changed during the move.", place.name())));
            }
            self.unlink(&place).await?;
        }
        self.sync_parent(top).await
    }
}

/// Refuses a name that the target disk cannot hold.
fn check_name(windows: bool, name: &str) -> Result<(), Fault> {
    if !windows {
        return Ok(());
    }
    match names::check(name, true) {
        Ok(checked) if checked == name => Ok(()),
        Ok(_) => Err(Fault::Refused(format!("{name}: a name on the other disk cannot start or end with a space"))),
        Err(why) => Err(Fault::Refused(format!("{name}: {why}"))),
    }
}
