#![forbid(unsafe_code)]
//! Changes of files and folders on the volumes of `storage-service`.
//!
//! [`run`] does one [`Change`]. It checks the volume and every path before the first write. The
//! Files window and the desktop API use this one entry, so both meet the same checks.
//!
//! [`Storage`] carries one request to the disk. Every request names the root of its volume as the
//! granted folder, so the service follows no link. A rename never replaces an entry. A disk that
//! rejects this mode gets no change.

use alloc::{string::String, vec, vec::Vec};
use core::fmt;
use core::future::Future;

use crate::storage_rpc::VfsMessage;
use crate::vfs_bridge::*;

pub mod downloads;
pub mod names;
pub mod place;
pub mod rules;
pub mod select;
mod transfer;
mod trash;

pub use place::Place;
pub use rules::{Claim, Hiberfile, Survey, Volume};
pub use transfer::{Clash, Way, is_unfinished};
pub use trash::{TRASH, trash_files};

/// One request to `storage-service`.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub vol: String,
    /// The request changes the disk.
    pub write: bool,
    pub op: u16,
    pub arg0: u64,
    pub arg1: u32,
    pub aux0: u32,
    /// Length of the granted folder in the path. A rename holds two of them, each in 16 bits.
    pub aux1: u32,
    pub payload: Vec<u8>,
}

/// Why a change stopped.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Fault {
    /// Answer of the file system.
    Status(i16),
    /// The disk left or the service restarted. The result of the last request is unknown.
    Lost,
    Cancelled,
    /// CranOS refuses the change. The text says why.
    Refused(String),
}

impl Fault {
    /// Writes the user-facing error text for `name` directly into `out` without extra intermediate allocations.
    pub fn write_text(&self, name: &str, out: &mut impl fmt::Write) -> fmt::Result {
        match self {
            Self::Status(status) => {
                out.write_str(name)?;
                out.write_str(": ")?;
                write_cause(out, *status)
            }
            Self::Lost => {
                out.write_str(name)?;
                out.write_str(
                    ": the disk stopped answering. Look at the folder before you try again.",
                )
            }
            Self::Cancelled => out.write_str("Stopped"),
            Self::Refused(why) => out.write_str(why),
        }
    }

    /// Appends the user-facing error text for `name` directly into `out` without clearing existing
    /// content (0 allocations when `out` has capacity).
    pub fn append_text_into(&self, name: &str, out: &mut String) {
        match self {
            Self::Status(status) => {
                out.push_str(name);
                out.push_str(": ");
                append_cause_into(*status, out);
            }
            Self::Lost => {
                out.push_str(name);
                out.push_str(
                    ": the disk stopped answering. Look at the folder before you try again.",
                );
            }
            Self::Cancelled => out.push_str("Stopped"),
            Self::Refused(why) => out.push_str(why),
        }
    }

    /// Formats the user-facing error text for `name` into a reusable `String` buffer (0 allocs when capacity fits).
    pub fn text_into(&self, name: &str, out: &mut String) {
        out.clear();
        self.append_text_into(name, out);
    }

    fn text(&self, name: &str) -> String {
        let cap = match self {
            Self::Status(status) => name.len() + 2 + cause_static(*status).map_or(32, str::len),
            Self::Lost => name.len() + 71,
            Self::Cancelled => 7,
            Self::Refused(why) => why.len(),
        };
        let mut out = String::with_capacity(cap);
        self.append_text_into(name, &mut out);
        out
    }
}

/// Static description for a known file system status code without heap allocation.
pub const fn cause_static(status: i16) -> Option<&'static str> {
    const EBUSY: i16 = -16;
    const EFBIG: i16 = -27;
    const ENAMETOOLONG: i16 = -36;
    const ELOOP: i16 = -40;
    let text = match status {
        STATUS_ENOENT => "it is not there any more",
        STATUS_EEXIST => "an item with this name exists",
        STATUS_ENOSPC | STATUS_EDQUOT => "the disk is full",
        STATUS_EROFS => "the disk is read-only now",
        STATUS_EACCES | STATUS_EPERM => "the disk refuses the change",
        STATUS_ESTALE => "it changed in the meantime",
        STATUS_EIO => "the disk reports an error",
        STATUS_EINVAL => "the disk does not accept this change",
        STATUS_ENOTEMPTY => "the folder is not empty",
        STATUS_ENOTDIR => "a part of the path is not a folder",
        STATUS_EXDEV | ELOOP => "the path goes through a link",
        EBUSY => "the disk still uses it",
        EFBIG => "the file is too large for this disk",
        ENAMETOOLONG => "the name is too long",
        _ => return None,
    };
    Some(text)
}

#[inline]
fn format_i32_dec(n: i32, buf: &mut [u8; 12]) -> &str {
    let neg = n < 0;
    let mut mag = n.unsigned_abs();
    let mut i = buf.len();
    loop {
        i -= 1;
        buf[i] = b'0' + (mag % 10) as u8;
        mag /= 10;
        if mag == 0 {
            break;
        }
    }
    if neg {
        i -= 1;
        buf[i] = b'-';
    }
    core::str::from_utf8(&buf[i..]).unwrap_or("0")
}

/// Appends human-readable text for a file system status directly into `out` without clearing
/// existing content or invoking `core::fmt`.
pub fn append_cause_into(status: i16, out: &mut String) {
    match cause_static(status) {
        Some(text) => out.push_str(text),
        None => {
            out.push_str("the disk reports error ");
            let mut buf = [0u8; 12];
            out.push_str(format_i32_dec(-i32::from(status), &mut buf));
        }
    }
}

/// Writes human-readable text for a file system status into reusable buffer `out` (clearing `out` first).
pub fn write_cause_into(status: i16, out: &mut String) {
    out.clear();
    append_cause_into(status, out);
}

/// Writes human-readable text for a file system status directly into `out`.
pub fn write_cause(out: &mut impl fmt::Write, status: i16) -> fmt::Result {
    match cause_static(status) {
        Some(text) => out.write_str(text),
        None => {
            out.write_str("the disk reports error ")?;
            let mut buf = [0u8; 12];
            out.write_str(format_i32_dec(-i32::from(status), &mut buf))
        }
    }
}

/// Text for a status of the file system.
pub fn cause(status: i16) -> String {
    if let Some(text) = cause_static(status) {
        return String::from(text);
    }
    let mut out = String::with_capacity(32);
    append_cause_into(status, &mut out);
    out
}

/// Validates a relative path candidate on the stack without allocating or case-folding.
///
/// Rejects empty paths, oversized paths, control characters, backslashes, empty/`//`/`.`/`..`
/// segments, and segments ending with ASCII whitespace.
pub fn is_safe_relative_subpath(path: &str) -> bool {
    if path.is_empty() || path.len() > MAX_VFS_PATH_BYTES {
        return false;
    }
    let bytes = path.as_bytes();
    if bytes[0] == b'/' || bytes[bytes.len() - 1] == b'/' {
        return false;
    }
    for seg in path.split('/') {
        if seg.is_empty() || seg == "." || seg == ".." {
            return false;
        }
        if seg.chars().any(|c| c.is_control() || c == '\\') {
            return false;
        }
        if seg.chars().next_back().is_some_and(char::is_whitespace) {
            return false;
        }
    }
    true
}

/// Returns `true` when `name` is reserved for CranOS internal copy staging or volume Trash.
pub fn is_cranos_hidden_name(name: &str) -> bool {
    is_unfinished(name) || name.eq_ignore_ascii_case(TRASH)
}

/// State of a running change.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Progress {
    /// Items that are done.
    pub done: u64,
    /// Name of the item in work.
    pub name: String,
    /// Bytes that a copy has written, and bytes of the whole copy.
    pub bytes: u64,
    pub all: u64,
}

/// The kernel side of a change.
pub trait Storage {
    /// Sends one request. An answer with a bad status is a [`Fault::Status`].
    fn call(&self, request: Request) -> impl Future<Output = Result<VfsMessage, Fault>> + Send;
    /// The volumes that CranOS knows now.
    fn volumes(&self) -> Vec<Volume>;
    /// Reads the start of the hibernation file of an NTFS volume without a mount. This read can wait for the disk.
    fn hiberfile(&self, vol: &str) -> impl Future<Output = Hiberfile> + Send;
    /// Files and folders that a setting names or a running program uses now.
    fn claims(&self) -> Vec<Claim>;
    /// The person asked to stop.
    fn cancelled(&self) -> bool;
    fn progress(&self, progress: Progress);
}

/// An item as the person saw it in the list.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Seen {
    pub place: Place,
    /// `None` when the caller did not look.
    pub is_dir: Option<bool>,
    /// Size of a file when another reader of the disk made the list. The change compares it, because
    /// the two readers could name the volumes in another order.
    pub size: Option<u64>,
}

/// A change in the words of the desktop API.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Ask {
    pub op: String,
    pub paths: Vec<String>,
    pub name: Option<String>,
    /// Allows a change that nobody can take back.
    pub confirm: bool,
    /// Folder that gets the items.
    pub to: Option<String>,
    /// `keep_both`, `replace` or `skip`.
    pub clash: Option<String>,
}

impl Ask {
    /// `date` is the time for the Trash, like `2026-12-23T18:00:00`.
    pub fn change(&self, date: String) -> Result<Change, String> {
        let parse_single = || -> Result<Place, String> {
            if self.paths.len() == 1 {
                return Place::parse(&self.paths[0]);
            }
            for path in &self.paths {
                Place::parse(path)?;
            }
            let mut msg = String::with_capacity(self.op.len() + 15);
            msg.push_str(&self.op);
            msg.push_str(" needs one path");
            Err(msg)
        };
        let parse_seen = || -> Result<Vec<Seen>, String> {
            let mut items = Vec::with_capacity(self.paths.len());
            for path in &self.paths {
                items.push(Seen {
                    place: Place::parse(path)?,
                    is_dir: None,
                    size: None,
                });
            }
            if items.is_empty() {
                let mut msg = String::with_capacity(self.op.len() + 13);
                msg.push_str(&self.op);
                msg.push_str(" needs a path");
                return Err(msg);
            }
            Ok(items)
        };
        match self.op.as_str() {
            "new_folder" => Ok(Change::NewFolder {
                folder: parse_single()?,
                name: self.name.clone(),
            }),
            "rename" => {
                let item = Seen {
                    place: parse_single()?,
                    is_dir: None,
                    size: None,
                };
                let name = self.name.clone().ok_or("rename needs a name")?;
                Ok(Change::Rename { item, name })
            }
            "trash" => Ok(Change::Trash {
                items: parse_seen()?,
                date,
            }),
            "put_back" => Ok(Change::PutBack {
                items: parse_seen()?,
            }),
            "copy" | "move" => {
                let items = parse_seen()?;
                let to_raw = self.to.as_deref().ok_or_else(|| {
                    let mut msg = String::with_capacity(self.op.len() + 22);
                    msg.push_str(&self.op);
                    msg.push_str(" needs the folder \"to\"");
                    msg
                })?;
                let to = Place::parse(to_raw)?;
                let clash = match self.clash.as_deref() {
                    None => None,
                    Some("keep_both") => Some(Clash::KeepBoth),
                    Some("replace") => Some(Clash::Replace),
                    Some("skip") => Some(Clash::Skip),
                    Some(other) => {
                        let mut msg = String::with_capacity(32 + other.len());
                        msg.push_str("CranOS does not know the answer ");
                        msg.push_str(other);
                        return Err(msg);
                    }
                };
                let way = if self.op == "copy" {
                    Way::Copy
                } else {
                    Way::Move
                };
                Ok(Change::Transfer {
                    items,
                    to,
                    way,
                    clash,
                    date,
                })
            }
            "empty_trash" => {
                let single = parse_single()?;
                if !self.confirm {
                    return Err(
                        "empty_trash deletes files for good. Send \"confirm\": true.".into(),
                    );
                }
                Ok(Change::EmptyTrash {
                    vol: single.vol().into(),
                })
            }
            other => {
                for path in &self.paths {
                    Place::parse(path)?;
                }
                let mut msg = String::with_capacity(32 + other.len());
                msg.push_str("CranOS does not know the change ");
                msg.push_str(other);
                Err(msg)
            }
        }
    }
}

/// A change that a person asked for.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Change {
    /// Creates a folder with this name, or with the next free name when it is `None`.
    NewFolder {
        folder: Place,
        name: Option<String>,
    },
    Rename {
        item: Seen,
        name: String,
    },
    /// Moves items to the Trash of their volume. `date` is `YYYY-MM-DDThh:mm:ss`.
    Trash {
        items: Vec<Seen>,
        date: String,
    },
    PutBack {
        items: Vec<Seen>,
    },
    EmptyTrash {
        vol: String,
    },
    /// Copies or moves items into the folder `to`. Without an answer in `clash` a name that the
    /// folder has already changes nothing, and [`Done::asks`] holds the names.
    Transfer {
        items: Vec<Seen>,
        to: Place,
        way: Way,
        clash: Option<Clash>,
        date: String,
    },
}

impl Change {
    /// True when the change can add or remove an entry on this volume.
    pub fn touches(&self, vol: &str) -> bool {
        let source = match self {
            Self::Transfer { items, .. } => items.first().map(|item| item.place.vol()),
            _ => None,
        };
        self.vol() == vol || source == Some(vol)
    }

    /// The volume that gets the change. A move takes the items from another volume perhaps.
    pub fn vol(&self) -> &str {
        match self {
            Self::Transfer { to, .. } => to.vol(),
            Self::NewFolder { folder, .. } => folder.vol(),
            Self::Rename { item, .. } => item.place.vol(),
            Self::Trash { items, .. } | Self::PutBack { items } => {
                items.first().map_or("", |item| item.place.vol())
            }
            Self::EmptyTrash { vol } => vol,
        }
    }

    /// Stack-allocated volume tuple `(volumes, count)`, source first when different, with 0 heap allocations.
    pub fn volumes_array(&self) -> ([&str; 2], usize) {
        let mut out = [""; 2];
        let mut len = 0;
        if let Self::Transfer { items, .. } = self
            && let Some(first) = items.first()
        {
            out[0] = first.place.vol();
            len = 1;
        }
        let target = self.vol();
        if len == 0 || out[0] != target {
            out[len] = target;
            len += 1;
        }
        (out, len)
    }

    /// Appends the volumes needed by this change into `out` (reusing existing capacity).
    pub fn volumes_into<'a>(&'a self, out: &mut Vec<&'a str>) {
        out.clear();
        let (vols, len) = self.volumes_array();
        out.extend_from_slice(&vols[..len]);
    }

    /// The volumes that the change needs, first the one that it reads.
    pub fn volumes(&self) -> Vec<&str> {
        let (vols, len) = self.volumes_array();
        let mut volumes = Vec::with_capacity(len);
        volumes.extend_from_slice(&vols[..len]);
        volumes
    }

    /// Text for the time of the work.
    pub fn doing(&self) -> &'static str {
        match self {
            Self::NewFolder { .. } => "Making the folder",
            Self::Rename { .. } => "Renaming",
            Self::Trash { .. } => "Moving to the Trash",
            Self::PutBack { .. } => "Putting back",
            Self::EmptyTrash { .. } => "Emptying the Trash",
            Self::Transfer { way: Way::Copy, .. } => "Copying",
            Self::Transfer { way: Way::Move, .. } => "Moving",
        }
    }
}

/// Result of a change.
#[derive(Clone, Debug, Default, PartialEq, Eq)]
pub struct Done {
    pub message: String,
    /// The items at their new places.
    pub places: Vec<Place>,
    /// Names that the target folder has already. The change waits for an answer and did nothing.
    pub asks: Vec<String>,
}

/// Does one change. An error says what the disk holds now when a part of the work is done.
pub async fn run(storage: &impl Storage, change: &Change) -> Result<Done, String> {
    let disk = Disk(storage);
    let vol = change.vol();
    let survey = look(storage, vol).await?;
    match change {
        Change::NewFolder { folder, name } => {
            disk.new_folder(&survey, folder, name.as_deref()).await
        }
        Change::Rename { item, name } => disk.rename_item(&survey, item, name).await,
        Change::Trash { items, date } => disk.trash(&survey, items, date).await,
        Change::PutBack { items } => disk.put_back(&survey, items).await,
        Change::EmptyTrash { vol } => disk.empty_trash(&survey, vol).await,
        Change::Transfer {
            items,
            to,
            way,
            clash,
            date,
        } => {
            disk.transfer(
                &survey,
                &transfer::Transfer {
                    items,
                    to,
                    way: *way,
                    clash: *clash,
                    date,
                },
            )
            .await
        }
    }
}

/// Looks at a volume without a change. The window can then disable a command and say why.
pub async fn look(storage: &impl Storage, vol: &str) -> Result<Survey, String> {
    rules::survey(storage, vol)
        .await
        .map_err(|fault| fault.text(vol))
}

// Requests with the types of this module.
struct Disk<'a, S>(&'a S);

// Facts about one entry. A link is an entry of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Stat {
    size: u64,
    is_dir: bool,
    mode: u32,
    mtime: u32,
}

impl Stat {
    const KIND: u32 = 0o170000;

    fn is_link(&self) -> bool {
        self.mode & Self::KIND == 0o120000
    }

    fn is_file(&self) -> bool {
        self.mode & Self::KIND == 0o100000
    }

    // Nobody wrote to the entry between the two looks.
    fn same_file(&self, before: &Self) -> bool {
        self == before
    }
}

const O_EXCL: u32 = 0o200;
const RENAME_NOREPLACE: u32 = 1;

impl<S: Storage> Disk<'_, S> {
    async fn send_path(
        &self,
        vol: &str,
        write: bool,
        op: u16,
        args: (u64, u32, u32),
        path: (&[u8], u32),
        data: &[u8],
    ) -> Result<VfsMessage, Fault> {
        let (path_bytes, base) = path;
        let mut payload = Vec::with_capacity(path_bytes.len() + data.len());
        payload.extend_from_slice(path_bytes);
        payload.extend_from_slice(data);
        let (arg0, arg1, aux0) = args;
        self.0
            .call(Request {
                vol: vol.into(),
                write,
                op,
                arg0,
                arg1,
                aux0,
                aux1: base,
                payload,
            })
            .await
    }

    async fn send(
        &self,
        place: &Place,
        write: bool,
        op: u16,
        args: (u64, u32, u32),
        data: &[u8],
    ) -> Result<VfsMessage, Fault> {
        let mut payload = Vec::with_capacity(place.request_path_len() + data.len());
        let base = place.write_request_path(&mut payload)?;
        if !data.is_empty() {
            payload.extend_from_slice(data);
        }
        let (arg0, arg1, aux0) = args;
        self.0
            .call(Request {
                vol: place.vol().into(),
                write,
                op,
                arg0,
                arg1,
                aux0,
                aux1: base,
                payload,
            })
            .await
    }

    async fn stat(&self, place: &Place) -> Result<Stat, Fault> {
        let reply = self.send(place, false, OP_STAT, (0, 0, 0), &[]).await?;
        Ok(Stat {
            size: reply.arg0,
            is_dir: reply.arg1 & FLAG_IS_DIR != 0,
            mode: reply.aux0,
            mtime: reply.aux1,
        })
    }

    async fn exists(&self, place: &Place) -> Result<bool, Fault> {
        match self.stat(place).await {
            Ok(_) => Ok(true),
            Err(Fault::Status(STATUS_ENOENT | STATUS_ENOTDIR)) => Ok(false),
            Err(fault) => Err(fault),
        }
    }

    // Returns one part of a folder and the place of the next part. Zero is the end.
    async fn page(&self, folder: &Place, cursor: u32) -> Result<(Vec<VfsDirEntry>, u32), Fault> {
        let limit = MAX_VFS_BULK_PAYLOAD_BYTES as u32;
        let reply = self
            .send(folder, false, OP_READDIR, (cursor.into(), limit, 0), &[])
            .await?;
        Ok((
            unpack_readdir_page(&reply.payload).map_err(Fault::Status)?,
            reply.arg1,
        ))
    }

    async fn list(&self, folder: &Place) -> Result<Vec<VfsDirEntry>, Fault> {
        let (mut entries, mut next) = self.page(folder, 0).await?;
        while next != 0 {
            let (more, after) = self.page(folder, next).await?;
            entries.extend(more);
            if after != 0 && after <= next {
                return Err(Fault::Status(STATUS_EIO));
            }
            next = after;
        }
        Ok(entries)
    }

    async fn read(&self, file: &Place, len: usize) -> Result<Vec<u8>, Fault> {
        self.read_at(file, 0, len).await
    }

    // Reads at most `len` bytes. The end of the file gives an empty part.
    async fn read_at(&self, file: &Place, at: u64, len: usize) -> Result<Vec<u8>, Fault> {
        Ok(self
            .send(file, false, OP_READ, (at, len as u32, 0), &[])
            .await?
            .payload)
    }

    async fn make_folder(&self, folder: &Place, mode: u32) -> Result<(), Fault> {
        self.send(folder, true, OP_MKDIR, (0, mode, 0), &[])
            .await
            .map(drop)
    }

    // Creates a file. An entry with this name is an error.
    async fn create(&self, file: &Place, mode: u32) -> Result<(), Fault> {
        self.send(file, true, OP_CREATE, (0, mode, O_EXCL), &[])
            .await
            .map(drop)
    }

    async fn write(&self, file: &Place, data: &[u8]) -> Result<(), Fault> {
        self.write_at(file, 0, data).await
    }

    async fn write_at(&self, file: &Place, mut offset: u64, mut data: &[u8]) -> Result<(), Fault> {
        let mut path_buf = [0u8; MAX_VFS_PATH_BYTES];
        let (path_bytes, base) = file.request_path_stack(&mut path_buf)?;
        let path_len = path_bytes.len();
        let vol = file.vol();
        while !data.is_empty() {
            let part = &data[..data.len().min(MAX_VFS_BULK_PAYLOAD_BYTES - path_len)];
            let wrote = self
                .send_path(
                    vol,
                    true,
                    OP_WRITE,
                    (offset, 0, path_len as u32),
                    (path_bytes, base),
                    part,
                )
                .await?
                .arg0;
            if wrote == 0 || wrote > part.len() as u64 {
                return Err(Fault::Status(STATUS_EIO));
            }
            offset += wrote;
            data = &data[wrote as usize..];
        }
        Ok(())
    }

    // Renames an entry on its volume. An entry at the new place is an error.
    async fn rename(&self, from: &Place, to: &Place) -> Result<(), Fault> {
        if from.vol() != to.vol() {
            return Err(Fault::Status(STATUS_EXDEV));
        }
        let mut payload = Vec::with_capacity(from.request_path_len() + to.request_path_len());
        let base = from.write_request_path(&mut payload)?;
        let aux0 = payload.len() as u32;
        let target_base = to.write_request_path(&mut payload)?;
        let request = Request {
            vol: from.vol().into(),
            write: true,
            op: OP_RENAME,
            arg0: 0,
            arg1: RENAME_NOREPLACE,
            aux0,
            aux1: base | target_base << 16,
            payload,
        };
        self.0.call(request).await.map(drop)
    }

    async fn unlink(&self, file: &Place) -> Result<(), Fault> {
        self.send(file, true, OP_UNLINK, (0, 0, 0), &[])
            .await
            .map(drop)
    }

    async fn remove_folder(&self, folder: &Place) -> Result<(), Fault> {
        self.send(folder, true, OP_RMDIR, (0, 0, 0), &[])
            .await
            .map(drop)
    }

    // Waits until the disk holds a file, or the entries of a folder.
    async fn sync(&self, place: &Place) -> Result<(), Fault> {
        match self.send(place, true, OP_FSYNC, (0, 0, 0), &[]).await {
            // Some file systems have no such request for a folder.
            Ok(_) | Err(Fault::Status(STATUS_EINVAL)) => Ok(()),
            Err(fault) => Err(fault),
        }
    }

    async fn sync_parent(&self, place: &Place) -> Result<(), Fault> {
        self.sync(&place.parent()).await
    }

    fn stopped(&self) -> Result<(), Fault> {
        if self.0.cancelled() {
            Err(Fault::Cancelled)
        } else {
            Ok(())
        }
    }

    // Refuses a new entry at `place`. A program that uses the folder keeps all its files.
    fn check_new(&self, survey: &Survey, place: &Place) -> Result<(), Fault> {
        // The next copy into the folder deletes an item with such a name.
        if is_unfinished(place.name()) {
            let mut msg = String::with_capacity(place.name().len() + 58);
            msg.push_str(place.name());
            msg.push_str(" is the name of a copy that is not complete. Use another name.");
            return Err(Fault::Refused(msg));
        }
        rules::refusal(survey, &[], place).map_or(Ok(()), |why| Err(Fault::Refused(why)))
    }

    // Refuses a change at `place`. The claims are read now, because a program can start at any time.
    fn check(&self, survey: &Survey, place: &Place) -> Result<(), Fault> {
        match rules::refusal(survey, &self.0.claims(), place) {
            Some(why) => Err(Fault::Refused(why)),
            None => Ok(()),
        }
    }

    // Checks that the disk holds the item from the list.
    async fn check_seen(&self, item: &Seen) -> Result<(), Fault> {
        let stat = self.stat(&item.place).await?;
        let same = item.is_dir.is_none_or(|is_dir| is_dir == stat.is_dir)
            && (stat.is_dir || item.size.is_none_or(|size| size == stat.size));
        if same {
            Ok(())
        } else {
            let mut msg = String::with_capacity(item.place.name().len() + 34);
            msg.push_str(item.place.name());
            msg.push_str(" changed. Open the folder again.");
            Err(Fault::Refused(msg))
        }
    }

    async fn new_folder(
        &self,
        survey: &Survey,
        folder: &Place,
        name: Option<&str>,
    ) -> Result<Done, String> {
        let wanted = name.unwrap_or(names::NEW_FOLDER);
        let made = async {
            let wanted = names::check(wanted, survey.windows_names()).map_err(Fault::Refused)?;
            let mut number = 1;
            let mut candidate = String::new();
            loop {
                names::numbered_into(wanted, number, &mut candidate);
                let place = folder.child(&candidate);
                place.check()?;
                self.check_new(survey, &place)?;
                match self.make_folder(&place, 0o755).await {
                    Err(Fault::Status(STATUS_EEXIST))
                        if name.is_none() && number < names::MAX_NUMBER =>
                    {
                        number += 1
                    }
                    Err(fault) => return Err(fault),
                    Ok(()) => {
                        self.sync(folder).await?;
                        return Ok(place);
                    }
                }
            }
        };
        let place = made.await.map_err(|fault| fault.text(wanted))?;
        let mut message = String::with_capacity(5 + place.name().len());
        message.push_str("Made ");
        message.push_str(place.name());
        Ok(Done {
            message,
            places: vec![place],
            ..Done::default()
        })
    }

    async fn rename_item(&self, survey: &Survey, item: &Seen, name: &str) -> Result<Done, String> {
        let from = &item.place;
        let renamed = async {
            let name = names::check(name, survey.windows_names()).map_err(Fault::Refused)?;
            let to = from.parent().child(name);
            to.check()?;
            self.check(survey, from)?;
            self.check_new(survey, &to)?;
            self.check_seen(item).await?;
            if to == *from {
                return Ok(to);
            }
            match self.rename(from, &to).await {
                Err(Fault::Status(STATUS_EEXIST)) => {
                    let mut msg = String::with_capacity(43 + name.len());
                    msg.push_str("The folder has another item with the name ");
                    msg.push_str(name);
                    return Err(Fault::Refused(msg));
                }
                done => done?,
            }
            self.sync_parent(&to).await?;
            Ok(to)
        };
        let place = renamed.await.map_err(|fault| fault.text(from.name()))?;
        let mut message = String::with_capacity(11 + place.name().len());
        message.push_str("Renamed to ");
        message.push_str(place.name());
        Ok(Done {
            message,
            places: vec![place],
            ..Done::default()
        })
    }

    // Deletes an entry and everything below it. A link goes away as an entry. Its target stays.
    //
    // Each look at a folder deletes a file, finds a folder below or deletes the folder itself. The
    // first error ends the work. `can_stop` is false for work that has to end.
    async fn delete(
        &self,
        top: &Place,
        is_dir: bool,
        done: &mut u64,
        can_stop: bool,
    ) -> Result<(), Fault> {
        let stopped = || if can_stop { self.stopped() } else { Ok(()) };
        if !is_dir {
            self.unlink(top).await?;
            *done += 1;
            return Ok(());
        }
        let mut folders = vec![top.clone()];
        while let Some(folder) = folders.pop() {
            stopped()?;
            let (entries, _) = self.page(&folder, 0).await?;
            if entries.is_empty() {
                self.remove_folder(&folder).await?;
                *done += 1;
                continue;
            }
            let base = folders.len();
            for entry in entries {
                stopped()?;
                let place = folder.child(&entry.name);
                if entry.is_dir {
                    folders.push(place);
                    continue;
                }
                self.0.progress(Progress {
                    done: *done,
                    name: entry.name,
                    ..Progress::default()
                });
                self.unlink(&place).await?;
                *done += 1;
            }
            // Keep `folder` below its pushed children so subtrees empty before removing `folder`.
            folders.push(folder);
            folders[base..].rotate_right(1);
        }
        Ok(())
    }
}

/// Reads a folder through the service, for the window after a change.
pub async fn list(storage: &impl Storage, folder: &Place) -> Result<Vec<VfsDirEntry>, String> {
    Disk(storage)
        .list(folder)
        .await
        .map_err(|fault| fault.text(folder.name()))
}
