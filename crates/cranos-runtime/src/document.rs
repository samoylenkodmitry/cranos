//! One document that a guest can change.
//!
//! Open gives a program one file and not its folder. Many programs save through a second file: they
//! write a new file next to the document and rename it, or they rename the document first and write
//! a new one. The guest sees a folder with the document and with the files that it made there
//! itself. Each such file has a hidden name in the real folder.
//!
//! The document exists under its real name at every moment. The guest can delete or rename it. The
//! old content then stays in place until the guest gives a new complete content.

#![forbid(unsafe_code)]

use alloc::{string::String, vec::Vec};

use sha2::{Digest, Sha256};

use crate::vfs_bridge::{
    STATUS_EACCES, STATUS_EEXIST, STATUS_EINVAL, STATUS_ENOENT, STATUS_ENOSPC, Vfs2Request,
};

/// Every hidden file starts with this name.
pub const HIDDEN: &str = ".cran-save-";
// The files that a program can have next to the document at one time.
const MAX_FILES: usize = 16;
const MAX_WASTE: usize = 32;
/// The request to make a new file fails when the name exists.
pub const O_EXCL: u32 = 0o200;
pub const O_TRUNC: u32 = 0o1000;
const RENAME_NOREPLACE: u32 = 1;

// The state of the document name in the guest.
#[derive(Clone, Debug, PartialEq, Eq)]
enum Name {
    // The guest sees the real document.
    Document,
    // The guest deleted or renamed it.
    Gone,
    // The guest made a new file with this name. A hidden file has its content until the next flush.
    New(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
enum Place {
    Hidden(String),
    // The real document under another name. The guest can only read it.
    Document,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum PlaceRef<'a> {
    Hidden(&'a str),
    Document,
}

#[derive(Clone, Debug)]
struct File {
    name: String,
    place: Place,
}

/// What one request needs from the volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Step {
    /// The volume does not change.
    Nothing,
    /// The same request for this name in the real folder.
    Same(String),
    /// A new empty file. The request fails when the name exists.
    Create(String),
    Remove(String),
    /// The hidden file becomes the document in one step. `keep_old` gives the old content the
    /// hidden name.
    Replace {
        hidden: String,
        keep_old: bool,
    },
}

/// The change of the names after a successful step.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Change {
    None,
    DocumentIs(NewName),
    Add {
        name: String,
        hidden: String,
    },
    Drop(String),
    Replaced {
        hidden: String,
        helper: Option<String>,
    },
}

/// The document name gets a new file or no file.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum NewName {
    Gone,
    File(String),
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Plan {
    pub step: Step,
    pub change: Change,
}

impl Plan {
    fn only(step: Step) -> Self {
        Self {
            step,
            change: Change::None,
        }
    }
}

#[derive(Clone, Debug)]
pub struct Document {
    // The name in the guest. It has only simple letters.
    shown: String,
    // The name on the volume.
    real: String,
    // The start of all hidden names of this session.
    mark: String,
    next: u32,
    name: Name,
    files: Vec<File>,
    // Hidden files without a name in the guest.
    waste: Vec<String>,
    // The volume has not confirmed this new file yet. The guest can end before that.
    unconfirmed: Option<String>,
    // Requests of the guest that change a file and have no answer yet.
    running: u32,
    // The person took the right back.
    stopped: bool,
}

impl Document {
    /// `session` is a number that no other session used for this document.
    pub fn new(shown: &str, real: &str, session: u64) -> Self {
        let mut mark = String::with_capacity(HIDDEN.len() + 34);
        hidden_start_into(real, &mut mark);
        push_hex_u64(&mut mark, session);
        mark.push('-');
        Self {
            shown: String::from(shown),
            real: String::from(real),
            mark,
            next: 1,
            name: Name::Document,
            files: Vec::new(),
            waste: Vec::new(),
            unconfirmed: None,
            running: 0,
            stopped: false,
        }
    }

    /// A request goes to the volume. [`Self::ended`] follows after its answer.
    pub fn began(&mut self) {
        self.running += 1;
    }

    /// Returns `true` when the document has to end now, because the person took the right back.
    pub fn ended(&mut self) -> bool {
        self.running = self.running.saturating_sub(1);
        self.stopped && self.running == 0
    }

    /// The person takes the right back. No new request can begin. Returns `true` when the document has
    /// to end now. Otherwise the last request does that, so nothing changes the file after the end.
    pub fn stop(&mut self) -> bool {
        self.stopped = true;
        self.running == 0
    }

    pub fn is_stopped(&self) -> bool {
        self.stopped
    }

    pub fn real(&self) -> &str {
        &self.real
    }

    /// Returns `true` for a hidden file of this session.
    pub fn owns(&self, real_name: &str) -> bool {
        real_name.starts_with(&self.mark)
    }

    /// The person opens the document again. The guest sees it again, also after a delete.
    pub fn show_again(&mut self) {
        self.stopped = false;
        self.set_name(Name::Document);
        self.files.retain(|f| f.place != Place::Document);
    }

    /// Appends all hidden files held by this session into `out` after clearing it, reusing capacity.
    pub fn end_into(&mut self, out: &mut Vec<String>) {
        self.set_name(Name::Document);
        out.clear();
        out.append(&mut self.waste);
        out.extend(self.unconfirmed.take());
        for file in self.files.drain(..) {
            if let Place::Hidden(hidden) = file.place {
                out.push(hidden);
            }
        }
    }

    /// Ends the access and returns the hidden files. The document needs none of them.
    pub fn end(&mut self) -> Vec<String> {
        let mut out = Vec::new();
        self.end_into(&mut out);
        out
    }

    /// Moves pending waste paths into `out` (after clearing `out`), reusing `out` capacity.
    pub fn take_waste_into(&mut self, out: &mut Vec<String>) {
        out.clear();
        out.append(&mut self.waste);
    }

    /// Takes the hidden files that have no name in the guest any more. The caller deletes them.
    pub fn take_waste(&mut self) -> Vec<String> {
        core::mem::take(&mut self.waste)
    }

    /// The names that the guest sees in the folder of the document.
    pub fn list(&self) -> Vec<&str> {
        let mut out = Vec::with_capacity(usize::from(self.name != Name::Gone) + self.files.len());
        self.list_into(&mut out);
        out
    }

    /// Appends the names visible to the guest into `out` after clearing it, reusing capacity with zero heap allocations.
    pub fn list_into<'a>(&'a self, out: &mut Vec<&'a str>) {
        out.clear();
        if self.name != Name::Gone {
            out.push(self.shown.as_str());
        }
        for f in &self.files {
            out.push(f.name.as_str());
        }
    }

    /// Resolves `name` to its real backing name on the volume without cloning.
    #[inline]
    pub fn resolve_same(&self, name: &str) -> Result<&str, i16> {
        match self.place_ref(name).ok_or(STATUS_ENOENT)? {
            PlaceRef::Hidden(hidden) => Ok(hidden),
            PlaceRef::Document => Ok(self.real.as_str()),
        }
    }

    /// Plans a non-mutating request (`Read`, `Write` to a writable target, `Truncate`, `Chmod`, etc.) without allocating;
    /// returns `None` when the request mutates document name state (`Create`, `Unlink`, or `Fsync` replacing the document).
    pub fn plan_readonly_or_same(
        &self,
        name: &str,
        request: &Vfs2Request,
    ) -> Option<Result<&str, i16>> {
        match request {
            Vfs2Request::Create { .. } | Vfs2Request::Unlink { .. } => None,
            Vfs2Request::Fsync { .. }
                if name == self.shown && matches!(self.name, Name::New(_)) =>
            {
                None
            }
            Vfs2Request::Mkdir { .. } | Vfs2Request::Rmdir { .. } | Vfs2Request::Symlink { .. } => {
                Some(Err(STATUS_EACCES))
            }
            _ => {
                let Some(place) = self.place_ref(name) else {
                    return Some(Err(STATUS_ENOENT));
                };
                match place {
                    PlaceRef::Document
                        if name != self.shown
                            && matches!(
                                request,
                                Vfs2Request::Write { .. }
                                    | Vfs2Request::Truncate { .. }
                                    | Vfs2Request::Fallocate { .. }
                                    | Vfs2Request::Chmod { .. }
                                    | Vfs2Request::Utimens { .. }
                            ) =>
                    {
                        Some(Err(STATUS_EACCES))
                    }
                    PlaceRef::Document => Some(Ok(self.real.as_str())),
                    PlaceRef::Hidden(hidden) => Some(Ok(hidden)),
                }
            }
        }
    }

    /// Plans a request for `name` directly into `out`, reusing existing `Step::Same` string capacity
    /// with zero steady-state heap allocations on read/write/stat/metadata requests.
    pub fn plan_into(
        &mut self,
        name: &str,
        request: &Vfs2Request,
        out: &mut Plan,
    ) -> Result<(), i16> {
        match request {
            Vfs2Request::Create { flags, .. } => self.create_into(name, *flags, out),
            Vfs2Request::Unlink { .. } => self.remove_into(name, out),
            Vfs2Request::Fsync { .. } if name == self.shown => match &self.name {
                Name::New(hidden) => {
                    let hidden = hidden.clone();
                    *out = self.replace(hidden, None);
                    Ok(())
                }
                _ => {
                    let real = self.resolve_same(name)?;
                    assign_plan_same(out, real);
                    Ok(())
                }
            },
            _ => match self.plan_readonly_or_same(name, request) {
                Some(Ok(real_name)) => {
                    assign_plan_same(out, real_name);
                    Ok(())
                }
                Some(Err(status)) => Err(status),
                None => {
                    let real = self.resolve_same(name)?;
                    assign_plan_same(out, real);
                    Ok(())
                }
            },
        }
    }

    /// Plans a request for the file `name`. `Err` holds the status for the guest.
    pub fn plan(&mut self, name: &str, request: &Vfs2Request) -> Result<Plan, i16> {
        let mut out = Plan::only(Step::Nothing);
        self.plan_into(name, request, &mut out)?;
        Ok(out)
    }

    /// Plans a rename directly into `out`, reusing buffers cleanly on no-op and revert paths.
    pub fn plan_rename_into(
        &mut self,
        from: &str,
        to: &str,
        flags: u32,
        out: &mut Plan,
    ) -> Result<(), i16> {
        if flags & !RENAME_NOREPLACE != 0 {
            return Err(STATUS_EINVAL);
        }
        let place_from = self.place_ref(from).ok_or(STATUS_ENOENT)?;
        if flags & RENAME_NOREPLACE != 0 && self.place_ref(to).is_some() {
            return Err(STATUS_EEXIST);
        }
        if from == to {
            out.step = Step::Nothing;
            out.change = Change::None;
            return Ok(());
        }
        if to == self.shown {
            match place_from {
                PlaceRef::Hidden(hidden) => {
                    let hidden = String::from(hidden);
                    *out = self.replace(hidden, Some(String::from(from)));
                }
                // The program takes its rename back.
                PlaceRef::Document => {
                    self.show_again();
                    out.step = Step::Nothing;
                    out.change = Change::None;
                }
            }
            return Ok(());
        }
        check_name(to)?;
        self.forget(to);
        if from == self.shown {
            let moved_place = match core::mem::replace(&mut self.name, Name::Gone) {
                Name::New(hidden) => Place::Hidden(hidden),
                Name::Document | Name::Gone => Place::Document,
            };
            self.files.push(File {
                name: String::from(to),
                place: moved_place,
            });
        } else if let Some(file) = self.files.iter_mut().find(|f| f.name == from) {
            file.name.clear();
            file.name.push_str(to);
        }
        out.step = Step::Nothing;
        out.change = Change::None;
        Ok(())
    }

    /// Plans a rename in the folder of the document.
    pub fn plan_rename(&mut self, from: &str, to: &str, flags: u32) -> Result<Plan, i16> {
        let mut out = Plan::only(Step::Nothing);
        self.plan_rename_into(from, to, flags, &mut out)?;
        Ok(out)
    }

    /// Notes that the step of a plan succeeded. `kept_old` is the answer of a replace.
    pub fn done(&mut self, change: Change, kept_old: bool) {
        match change {
            Change::None => {}
            Change::DocumentIs(NewName::Gone) => self.name = Name::Gone,
            Change::DocumentIs(NewName::File(hidden)) => {
                self.unconfirmed = None;
                self.set_name(Name::New(hidden));
            }
            Change::Add { name, hidden } => {
                self.unconfirmed = None;
                self.files.push(File {
                    name,
                    place: Place::Hidden(hidden),
                });
            }
            Change::Drop(name) => self.files.retain(|f| f.name != name),
            Change::Replaced { hidden, helper } => {
                if let Some(helper) = helper {
                    self.files.retain(|f| f.name != helper);
                }
                if matches!(&self.name, Name::New(cur) if cur == &hidden) {
                    self.name = Name::Document;
                } else {
                    self.set_name(Name::Document);
                }
                // The other name of the old document now has the content that the replace kept.
                if let Some(at) = self.files.iter().position(|f| f.place == Place::Document) {
                    if kept_old {
                        self.files[at].place = Place::Hidden(hidden);
                    } else {
                        self.files.remove(at);
                    }
                } else if kept_old {
                    self.waste.push(hidden);
                }
            }
        }
    }

    /// Notes that the volume refused the step of a plan. A new file does not exist then.
    pub fn refused(&mut self, change: &Change) {
        let (Change::Add { hidden, .. } | Change::DocumentIs(NewName::File(hidden))) = change
        else {
            return;
        };
        if self.unconfirmed.as_ref() == Some(hidden) {
            self.unconfirmed = None;
        }
    }

    fn create_into(&mut self, name: &str, flags: u32, out: &mut Plan) -> Result<(), i16> {
        match self.place_ref(name) {
            Some(_) if flags & O_EXCL != 0 => Err(STATUS_EEXIST),
            Some(PlaceRef::Document) if name != self.shown => Err(STATUS_EACCES),
            Some(PlaceRef::Hidden(hidden)) => {
                assign_plan_same(out, hidden);
                Ok(())
            }
            Some(PlaceRef::Document) => {
                assign_plan_same(out, &self.real);
                Ok(())
            }
            None => {
                check_name(name)?;
                if name != self.shown && self.files.len() >= MAX_FILES {
                    return Err(STATUS_ENOSPC);
                }
                let hidden = self.new_hidden()?;
                let change = if name == self.shown {
                    Change::DocumentIs(NewName::File(hidden.clone()))
                } else {
                    Change::Add {
                        name: String::from(name),
                        hidden: hidden.clone(),
                    }
                };
                self.unconfirmed = Some(hidden.clone());
                out.step = Step::Create(hidden);
                out.change = change;
                Ok(())
            }
        }
    }

    fn remove_into(&mut self, name: &str, out: &mut Plan) -> Result<(), i16> {
        let place = self.place_ref(name).ok_or(STATUS_ENOENT)?;
        match place {
            PlaceRef::Hidden(hidden) => {
                let step = Step::Remove(String::from(hidden));
                let change = if name == self.shown {
                    Change::DocumentIs(NewName::Gone)
                } else {
                    Change::Drop(String::from(name))
                };
                out.step = step;
                out.change = change;
                Ok(())
            }
            PlaceRef::Document => {
                if name == self.shown {
                    self.name = Name::Gone;
                } else {
                    self.files.retain(|f| f.name != name);
                }
                out.step = Step::Nothing;
                out.change = Change::None;
                Ok(())
            }
        }
    }

    fn replace(&mut self, hidden: String, helper: Option<String>) -> Plan {
        let keep_old = self.files.iter().any(|f| f.place == Place::Document);
        Plan {
            step: Step::Replace {
                hidden: hidden.clone(),
                keep_old,
            },
            change: Change::Replaced { hidden, helper },
        }
    }

    #[inline]
    fn place_ref(&self, name: &str) -> Option<PlaceRef<'_>> {
        if name == self.shown {
            return match &self.name {
                Name::Document => Some(PlaceRef::Document),
                Name::Gone => None,
                Name::New(hidden) => Some(PlaceRef::Hidden(hidden.as_str())),
            };
        }
        self.files
            .iter()
            .find(|f| f.name == name)
            .map(|f| match &f.place {
                Place::Hidden(hidden) => PlaceRef::Hidden(hidden.as_str()),
                Place::Document => PlaceRef::Document,
            })
    }

    fn set_name(&mut self, name: Name) {
        if let Name::New(old) = core::mem::replace(&mut self.name, name) {
            self.waste.push(old);
        }
    }

    fn forget(&mut self, name: &str) {
        if let Some(at) = self.files.iter().position(|f| f.name == name)
            && let Place::Hidden(hidden) = self.files.remove(at).place
        {
            self.waste.push(hidden);
        }
    }

    fn new_hidden(&mut self) -> Result<String, i16> {
        // The volume refused the last new file, or its answer got lost.
        self.waste.extend(self.unconfirmed.take());
        if self.waste.len() >= MAX_WASTE {
            return Err(STATUS_ENOSPC);
        }
        let mut digits = [0u8; 10];
        let mut n = self.next;
        let mut pos = digits.len();
        loop {
            pos -= 1;
            digits[pos] = b'0' + (n % 10) as u8;
            n /= 10;
            if n == 0 {
                break;
            }
        }
        let tail = &digits[pos..];
        let mut name = String::with_capacity(self.mark.len() + tail.len());
        name.push_str(&self.mark);
        if let Ok(s) = core::str::from_utf8(tail) {
            name.push_str(s);
        }
        self.next += 1;
        Ok(name)
    }
}

#[inline]
fn assign_plan_same(out: &mut Plan, real: &str) {
    out.change = Change::None;
    if let Step::Same(existing) = &mut out.step {
        existing.clear();
        existing.push_str(real);
    } else {
        out.step = Step::Same(String::from(real));
    }
}

#[inline]
fn fnv1a_64(real: &str) -> u64 {
    real.bytes().fold(0xcbf2_9ce4_8422_2325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

#[inline]
fn push_hex_u64(out: &mut String, val: u64) {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut buf = [0u8; 16];
    let mut v = val;
    for slot in buf.iter_mut().rev() {
        *slot = HEX[(v & 0xf) as usize];
        v >>= 4;
    }
    if let Ok(s) = core::str::from_utf8(&buf) {
        out.push_str(s);
    }
}

/// The place of a new file beside `file`, with a hidden name. The number is the length of the folder.
/// `session` is a number that no other session used for this file.
pub fn beside(file: &str, session: u64) -> Option<(usize, String)> {
    let mut out = String::new();
    let folder_len = beside_into(file, session, &mut out)?;
    Some((folder_len, out))
}

/// Writes the hidden draft path beside `file` into `out` after clearing it, returning the folder prefix length.
pub fn beside_into(file: &str, session: u64, out: &mut String) -> Option<usize> {
    let (folder, name) = file.rsplit_once('/')?;
    if folder.is_empty() || matches!(name, "" | "." | "..") {
        return None;
    }
    out.clear();
    let want = folder.len() + 1 + HIDDEN.len() + 33;
    if out.capacity() < want {
        out.reserve(want);
    }
    out.push_str(folder);
    out.push('/');
    out.push_str(HIDDEN);
    push_hex_u64(out, fnv1a_64(name));
    out.push('-');
    push_hex_u64(out, session);
    Some(folder.len())
}

/// Appends [`hidden_start`] for `real` into `out` after clearing it.
pub fn hidden_start_into(real: &str, out: &mut String) {
    out.clear();
    let want = HIDDEN.len() + 17;
    if out.capacity() < want {
        out.reserve(want);
    }
    out.push_str(HIDDEN);
    push_hex_u64(out, fnv1a_64(real));
    out.push('-');
}

/// The start of the hidden names for one document, in all sessions. A later session uses it to find
/// the files that a power loss left.
pub fn hidden_start(real: &str) -> String {
    let mut out = String::new();
    hidden_start_into(real, &mut out);
    out
}

/// CranOS makes this file once. No program can read it.
pub const SECRET_FILE_NAME: &str = "OPENED.KEY";

/// The number in the address of an opened file, `/grants/<number>/<name>`. The same file gets the same
/// number after each start, so a program finds the files of its last session. The number tells nothing
/// about the path. The caller takes the next number when another file in this guest has it.
pub fn grant_number(secret: &[u8; 32], volume_id: &[u8], path: &str) -> u64 {
    let mut hash = Sha256::new();
    hash.update(secret);
    hash.update([volume_id.len() as u8]);
    hash.update(volume_id);
    hash.update(path.as_bytes());
    let hash: [u8; 32] = hash.finalize().into();
    let [a, b, c, d, e, f, g, h, ..] = hash;
    // A guest reads the number in decimal digits. A number with 53 bits is exact in every program.
    (u64::from_le_bytes([a, b, c, d, e, f, g, h]) >> 11).max(1)
}

/// Splits `/grants/<number>/<name>`. The name is empty for the folder itself.
pub fn grant_place(path: &str) -> Option<(u64, &str)> {
    let rest = path.strip_prefix("/grants/")?;
    let (id, name) = rest.split_once('/').unwrap_or((rest, ""));
    (!name.contains('/')).then_some((id.parse().ok()?, name))
}

fn check_name(name: &str) -> Result<(), i16> {
    let valid = !name.is_empty()
        && name.len() <= 255
        && name != "."
        && name != ".."
        && !name.bytes().any(|b| b == b'/' || b == 0);
    if valid { Ok(()) } else { Err(STATUS_EINVAL) }
}
