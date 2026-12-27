//! The Trash of a volume. It follows the Trash specification of freedesktop.org, so a Linux desktop
//! finds the same items.
//!
//! `/.Trash-0/files` holds the items and `/.Trash-0/info` their old paths. Both lie on the volume of
//! the item, so the move is one rename. The old path is on the disk before the rename. A power loss
//! between the two steps leaves the item at its old place.

use alloc::{string::String, vec::Vec};

use super::{Disk, Done, Fault, Place, Progress, Seen, Storage, Survey, names, rules};
use crate::notices::push_u64_dec;
use crate::vfs_bridge::*;

/// Folder of the Trash in the root of the volume. The number is the Linux user of `storage-service`.
pub const TRASH: &str = ".Trash-0";
const INFO_END: &str = ".trashinfo";
const MAX_INFO_BYTES: usize = 4096;
const MAX_REASONS: usize = 3;

/// Folder with the items in the Trash of a volume.
pub fn trash_files(vol: &str) -> Place {
    Place::root(vol).child(TRASH).child("files")
}

fn trash_info(vol: &str) -> Place {
    Place::root(vol).child(TRASH).child("info")
}

fn info_of(vol: &str, name: &str) -> Place {
    let mut info_name = String::with_capacity(name.len() + INFO_END.len());
    info_name.push_str(name);
    info_name.push_str(INFO_END);
    trash_info(vol).child(&info_name)
}

fn write_info_text_into(place: &Place, date: &str, out: &mut String) {
    const HEX_UPPER: &[u8; 16] = b"0123456789ABCDEF";
    out.clear();
    let rel = place.path().trim_start_matches('/');
    out.reserve(32 + rel.len() + date.len());
    out.push_str("[Trash Info]\nPath=");
    for byte in rel.bytes() {
        if byte.is_ascii_alphanumeric() || b"-._~/".contains(&byte) {
            out.push(byte.into());
        } else {
            out.push('%');
            out.push(char::from(HEX_UPPER[(byte >> 4) as usize]));
            out.push(char::from(HEX_UPPER[(byte & 0x0F) as usize]));
        }
    }
    out.push_str("\nDeletionDate=");
    out.push_str(date);
    out.push('\n');
}

#[inline]
const fn hex_nibble(b: u8) -> Option<u8> {
    match b {
        b'0'..=b'9' => Some(b - b'0'),
        b'a'..=b'f' => Some(b - b'a' + 10),
        b'A'..=b'F' => Some(b - b'A' + 10),
        _ => None,
    }
}

fn parse_rel_place(vol: &str, path: &str) -> Option<Place> {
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

fn old_place(vol: &str, text: &[u8]) -> Option<Place> {
    let text = core::str::from_utf8(text).ok()?;
    let mut lines = text.lines();
    (lines.next()?.trim() == "[Trash Info]").then_some(())?;
    let coded = lines
        .find_map(|line| line.strip_prefix("Path="))?
        .as_bytes();
    if !coded.contains(&b'%') {
        let path = core::str::from_utf8(coded).ok()?;
        return parse_rel_place(vol, path);
    }
    let mut stack = [0u8; 1024];
    if coded.len() <= stack.len() {
        let mut len = 0usize;
        let mut at = 0usize;
        while let Some(&byte) = coded.get(at) {
            if byte == b'%' {
                let hi = hex_nibble(*coded.get(at + 1)?)?;
                let lo = hex_nibble(*coded.get(at + 2)?)?;
                stack[len] = (hi << 4) | lo;
                len += 1;
                at += 3;
            } else {
                stack[len] = byte;
                len += 1;
                at += 1;
            }
        }
        let path = core::str::from_utf8(&stack[..len]).ok()?;
        return parse_rel_place(vol, path);
    }
    let mut path = Vec::with_capacity(coded.len());
    let mut at = 0usize;
    while let Some(&byte) = coded.get(at) {
        if byte == b'%' {
            let hi = hex_nibble(*coded.get(at + 1)?)?;
            let lo = hex_nibble(*coded.get(at + 2)?)?;
            path.push((hi << 4) | lo);
            at += 3;
        } else {
            path.push(byte);
            at += 1;
        }
    }
    let path = String::from_utf8(path).ok()?;
    parse_rel_place(vol, &path)
}

fn check_back(survey: &Survey, place: &Place) -> Result<(), Fault> {
    rules::refuses_place(survey, place).map_or(Ok(()), |why| Err(Fault::Refused(why)))
}

pub(super) fn push_items_text_into(count: usize, out: &mut String) {
    if count == 1 {
        out.push_str("1 item");
    } else {
        push_u64_dec(out, count as u64);
        out.push_str(" items");
    }
}

impl<S: Storage> Disk<'_, S> {
    async fn need_folder(&self, folder: &Place) -> Result<(), Fault> {
        match self.make_folder(folder, 0o700).await {
            Ok(()) => return self.sync_parent(folder).await,
            Err(Fault::Status(STATUS_EEXIST)) => {}
            Err(fault) => return Err(fault),
        }
        if self.stat(folder).await?.is_dir {
            return Ok(());
        }
        let fpath = folder.path();
        let mut msg = String::with_capacity(64 + fpath.len());
        msg.push_str("The disk has a file or a link at ");
        msg.push_str(fpath);
        msg.push_str(", so it cannot have a Trash");
        Err(Fault::Refused(msg))
    }

    async fn need_trash(&self, vol: &str) -> Result<(), Fault> {
        for folder in [
            Place::root(vol).child(TRASH),
            trash_files(vol),
            trash_info(vol),
        ] {
            self.need_folder(&folder).await?;
        }
        Ok(())
    }

    pub(super) async fn to_trash(&self, place: &Place, date: &str) -> Result<Place, Fault> {
        self.need_trash(place.vol()).await?;
        self.trash_one(place, date).await
    }

    pub(super) async fn restore_from_trash(
        &self,
        kept: &Place,
        place: &Place,
    ) -> Result<(), Fault> {
        self.rename(kept, place).await?;
        self.sync_parent(place).await?;
        self.unlink(&info_of(kept.vol(), kept.name())).await
    }

    pub(super) async fn trash(
        &self,
        survey: &Survey,
        items: &[Seen],
        date: &str,
    ) -> Result<Done, String> {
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
            checked
                .await
                .map_err(|fault| fault.text(item.place.name()))?;
        }
        let files = trash_files(vol);
        self.need_trash(vol)
            .await
            .map_err(|fault| fault.text("The Trash"))?;
        let mut places = Vec::new();
        for item in items {
            let name = item.place.name();
            self.0.progress(Progress {
                done: places.len() as u64,
                name: name.into(),
                ..Progress::default()
            });
            let moved = async {
                self.stopped()?;
                self.check(survey, &item.place)?;
                let kept = self.trash_one(&item.place, date).await?;
                self.sync_parent(&item.place).await.map(|()| kept)
            };
            match moved.await {
                Ok(place) => places.push(place),
                Err(fault) => {
                    return Err(partly(
                        &fault.text(name),
                        places.len(),
                        items.len(),
                        "in the Trash",
                    ));
                }
            }
        }
        self.sync(&files)
            .await
            .map_err(|fault| fault.text("The Trash"))?;
        let mut message = String::with_capacity(32);
        message.push_str("Moved ");
        push_items_text_into(places.len(), &mut message);
        message.push_str(" to the Trash");
        Ok(Done {
            message,
            places,
            ..Done::default()
        })
    }

    async fn trash_one(&self, place: &Place, date: &str) -> Result<Place, Fault> {
        let vol = place.vol();
        // The text about the item has a longer name than the item.
        let short = names::shorten(place.name(), 255 - INFO_END.len() - " 9999".len());
        let mut info_buf = String::with_capacity(48 + place.path().len() + date.len());
        write_info_text_into(place, date, &mut info_buf);
        for number in 1..=names::MAX_NUMBER {
            let name = names::numbered(short, number);
            let info = info_of(vol, &name);
            match self.create(&info, 0o600).await {
                Err(Fault::Status(STATUS_EEXIST)) => continue,
                made => made?,
            }
            let target = trash_files(vol).child(&name);
            let moved = async {
                self.write(&info, info_buf.as_bytes()).await?;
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
        let pname = place.name();
        let mut msg = String::with_capacity(42 + pname.len());
        msg.push_str("The Trash has too many items with the name ");
        msg.push_str(pname);
        Err(Fault::Refused(msg))
    }

    pub(super) async fn put_back(&self, survey: &Survey, items: &[Seen]) -> Result<Done, String> {
        let mut places = Vec::with_capacity(items.len());
        for item in items {
            let name = item.place.name();
            self.0.progress(Progress {
                done: places.len() as u64,
                name: name.into(),
                ..Progress::default()
            });
            match self.put_back_one(survey, item).await {
                Ok(place) => places.push(place),
                Err(fault) => {
                    return Err(partly(&fault.text(name), places.len(), items.len(), "back"));
                }
            }
        }
        let mut message = String::with_capacity(32);
        message.push_str("Put back ");
        match places.as_slice() {
            [] => return Err("Select an item first".into()),
            [place] => message.push_str(&place.shown()),
            places => push_items_text_into(places.len(), &mut message),
        }
        Ok(Done {
            message,
            places,
            ..Done::default()
        })
    }

    async fn put_back_one(&self, survey: &Survey, item: &Seen) -> Result<Place, Fault> {
        self.stopped()?;
        let (from, vol) = (&item.place, item.place.vol());
        if from.parent() != trash_files(vol) {
            let fname = from.name();
            let mut msg = String::with_capacity(28 + fname.len());
            msg.push_str(fname);
            msg.push_str(" is not an item of the Trash");
            return Err(Fault::Refused(msg));
        }
        self.check_seen(item).await?;
        let info = info_of(vol, from.name());
        let Some(old) = self.old_place(from).await? else {
            let fname = from.name();
            let mut msg = String::with_capacity(36 + fname.len());
            msg.push_str("CranOS does not know the old place of ");
            msg.push_str(fname);
            return Err(Fault::Refused(msg));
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
        let oname = old.name();
        let mut msg = String::with_capacity(42 + oname.len());
        msg.push_str("The folder has too many items with the name ");
        msg.push_str(oname);
        Err(Fault::Refused(msg))
    }

    async fn old_place(&self, item: &Place) -> Result<Option<Place>, Fault> {
        match self
            .read(&info_of(item.vol(), item.name()), MAX_INFO_BYTES)
            .await
        {
            Err(Fault::Status(STATUS_ENOENT)) => Ok(None),
            text => Ok(old_place(item.vol(), &text?)),
        }
    }

    async fn check_delete(&self, item: &Place, is_dir: bool) -> Result<(), Fault> {
        if let Some(why) = rules::claimed(&self.0.claims(), item) {
            return Err(Fault::Refused(why));
        }
        let top_old = self.old_place(item).await?;
        if top_old.as_ref().is_some_and(rules::keeps_programs) {
            return Err(Fault::Refused(
                "It holds programs of CranOS. Put it back.".into(),
            ));
        }
        item.request_path()?;
        if !is_dir {
            return Ok(());
        }
        let mut waiting = Vec::new();
        for entry in self.list(item).await? {
            waiting.push((
                item.child(&entry.name),
                top_old.as_ref().map(|old| old.child(&entry.name)),
                entry.is_dir,
            ));
        }
        while let Some((place, old, is_dir)) = waiting.pop() {
            self.stopped()?;
            // A Linux desktop can move the folders of the programs to the Trash.
            if old.as_ref().is_some_and(rules::keeps_programs) {
                return Err(Fault::Refused(
                    "It holds programs of CranOS. Put it back.".into(),
                ));
            }
            place.request_path()?;
            if is_dir {
                let below = self.list(&place).await?.into_iter();
                waiting.extend(below.map(|entry| {
                    (
                        place.child(&entry.name),
                        old.as_ref().map(|old| old.child(&entry.name)),
                        entry.is_dir,
                    )
                }));
            }
        }
        Ok(())
    }

    pub(super) async fn empty_trash(&self, survey: &Survey, vol: &str) -> Result<Done, String> {
        if survey.snapshots() {
            return Err(
                "A folder on a Btrfs disk can hold a snapshot, so Files does not delete there."
                    .into(),
            );
        }
        let files = trash_files(vol);
        let items = match self.list(&files).await {
            Err(Fault::Status(STATUS_ENOENT)) => Vec::new(),
            items => items.map_err(|fault| fault.text("The Trash"))?,
        };
        let (mut done, mut deleted, mut kept_total) = (0, 0, 0usize);
        let mut kept_summary = String::new();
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
                Err(Fault::Refused(why)) => {
                    if kept_total < MAX_REASONS {
                        if !kept_summary.is_empty() {
                            kept_summary.push(' ');
                        }
                        kept_summary.push_str(&item.name);
                        kept_summary.push_str(" stays. ");
                        kept_summary.push_str(&why);
                    }
                    kept_total += 1;
                }
                Err(fault) => {
                    return Err(partly(
                        &fault.text(&item.name),
                        deleted,
                        items.len(),
                        "deleted",
                    ));
                }
            }
        }
        self.forget_lost_items(vol)
            .await
            .map_err(|fault| fault.text("The Trash"))?;
        if kept_total > 0 {
            if kept_total > MAX_REASONS {
                kept_summary.push_str(" And ");
                push_u64_dec(&mut kept_summary, (kept_total - MAX_REASONS) as u64);
                kept_summary.push_str(" more.");
            }
            return Err(partly(&kept_summary, deleted, items.len(), "deleted"));
        }
        Ok(Done {
            message: "The Trash is empty".into(),
            ..Done::default()
        })
    }

    async fn forget_lost_items(&self, vol: &str) -> Result<(), Fault> {
        let texts = match self.list(&trash_info(vol)).await {
            Err(Fault::Status(STATUS_ENOENT)) => return Ok(()),
            texts => texts?,
        };
        for text in texts {
            let Some(name) = text
                .name
                .strip_suffix(INFO_END)
                .filter(|name| !text.is_dir && !name.is_empty())
            else {
                continue;
            };
            if !self.exists(&trash_files(vol).child(name)).await? {
                self.unlink(&trash_info(vol).child(&text.name)).await?;
            }
        }
        self.sync(&trash_files(vol).parent()).await
    }
}

pub(super) fn partly(why: &str, done: usize, all: usize, state: &str) -> String {
    if done == 0 || all < 2 {
        return String::from(why);
    }
    let mut out = String::with_capacity(why.len() + 40 + state.len());
    out.push_str(why);
    out.push_str(" (");
    push_u64_dec(&mut out, done as u64);
    out.push_str(" of ");
    push_u64_dec(&mut out, all as u64);
    out.push_str(" items are ");
    out.push_str(state);
    out.push(')');
    out
}
