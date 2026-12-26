//! Changes of files that can be gone after a crash of the storage service.
//!
//! The service answers a write when Linux has it in the memory. A save to the drive (`fsync`) brings the
//! change to the disk before its answer. Without that, Linux writes it some time later. The bridge in a
//! guest keeps the times of such changes for each file and sends them with its requests. The list here
//! tells the person which program lost something.

use alloc::{string::String, vec::Vec};

use crate::surface::Binding;

/// Tenths of a second since the start of CranOS. 0 means no change.
pub type Time = u32;

/// Linux writes a change that is 30 s old and looks for one every 5 s. btrfs and XFS can need 30 s more
/// for the new size of a file. `vfs_ro.c` has the same number.
pub const WRITTEN_AFTER: Time = 900;
/// CranOS mounts ext4 with a commit of all names in each second.
pub const EXT4_NAMES_AFTER: Time = 30;
const MAX_FILES: usize = 32;

pub const fn time(now_ns: u64) -> Time {
    (now_ns / 100_000_000) as Time + 1
}

/// The first nanosecond after this time.
pub const fn end_of(time: Time) -> u64 {
    time as u64 * 100_000_000
}

/// Changes without a save to the drive. Between two of them is less time than [`WRITTEN_AFTER`].
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Unsaved {
    pub first: Time,
    pub last: Time,
}

impl Unsaved {
    pub const NONE: Self = Self { first: 0, last: 0 };

    pub const fn at(time: Time) -> Self {
        Self {
            first: time,
            last: time,
        }
    }

    /// Returns true when a crash at this time can have taken one of the changes.
    pub const fn lost_at(self, crash: Time) -> bool {
        self.last != 0 && self.first <= crash && crash < self.last.saturating_add(WRITTEN_AFTER)
    }
}

struct File {
    guest: Binding,
    vol: String,
    path: String,
    // The last change of the content.
    content: Time,
    // The last change of the name, and the time after which the disk has it.
    name: Time,
    name_after: Time,
    program: Option<String>,
}

impl File {
    fn is_lost(&self, crash: Time) -> bool {
        let name = self.name != 0
            && self.name <= crash
            && crash < self.name.saturating_add(self.name_after);
        name || Unsaved::at(self.content).lost_at(crash)
    }
}

/// A program with changes that can be gone.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Loss {
    pub guest: Binding,
    pub program: Option<String>,
    pub vol: String,
    /// The path of the file with the last change.
    pub path: String,
    pub more_files: bool,
}

/// The files that programs changed in the last time without a save to the drive.
#[derive(Default)]
pub struct UnsavedFiles {
    files: Vec<File>,
}

fn is_below(path: &str, top: &str) -> bool {
    path.strip_prefix(top)
        .is_some_and(|rest| rest.is_empty() || rest.starts_with('/'))
}

impl UnsavedFiles {
    pub const fn new() -> Self {
        Self { files: Vec::new() }
    }

    fn file(&mut self, guest: Binding, vol: &str, path: &str, now: Time) -> &mut File {
        let known = self
            .files
            .iter()
            .rposition(|f| f.guest == guest && f.path == path && f.vol == vol);
        let at = known.unwrap_or_else(|| {
            self.files
                .retain(|f| now < f.content.max(f.name).saturating_add(WRITTEN_AFTER));
            if self.files.iter().filter(|f| f.guest == guest).count() >= MAX_FILES {
                let oldest = self.files.iter().position(|f| f.guest == guest);
                oldest.map(|at| self.files.remove(at));
            }
            let program = self
                .files
                .iter()
                .find(|f| f.guest == guest)
                .and_then(|f| f.program.clone());
            let (vol, path) = (vol.into(), path.into());
            self.files.push(File {
                guest,
                vol,
                path,
                content: 0,
                name: 0,
                name_after: 0,
                program,
            });
            self.files.len() - 1
        });
        &mut self.files[at]
    }

    /// The program changed the content of a file.
    pub fn changed(&mut self, guest: Binding, vol: &str, path: &str, now: Time) {
        self.file(guest, vol, path, now).content = now;
    }

    /// The program renamed a file or a folder. The disk has the new name after `name_after`.
    pub fn moved(
        &mut self,
        guest: Binding,
        vol: &str,
        from: &str,
        to: &str,
        now: Time,
        name_after: Time,
    ) {
        self.removed(guest, vol, to);
        for file in self
            .files
            .iter_mut()
            .filter(|f| f.guest == guest && f.vol == vol)
        {
            if is_below(&file.path, from) {
                file.path.replace_range(..from.len(), to);
            }
        }
        let file = self.file(guest, vol, to, now);
        (file.name, file.name_after) = (now, name_after);
    }

    /// The program deleted a file or a folder.
    pub fn removed(&mut self, guest: Binding, vol: &str, path: &str) {
        self.files
            .retain(|f| f.guest != guest || f.vol != vol || !is_below(&f.path, path));
    }

    /// A save to the drive succeeded. It began at this time. A save of a folder keeps its names.
    pub fn saved(&mut self, guest: Binding, vol: &str, path: &str, began: Time) {
        for file in self
            .files
            .iter_mut()
            .filter(|f| f.guest == guest && f.vol == vol)
        {
            let own = file.path == path;
            let in_folder = file
                .path
                .rsplit_once('/')
                .is_some_and(|(folder, _)| folder == path);
            if own && file.content <= began {
                file.content = 0;
            }
            if (own || in_folder) && file.name <= began {
                file.name = 0;
            }
        }
        self.files.retain(|f| f.content != 0 || f.name != 0);
    }

    /// The disk has all changes of this volume from before this time.
    pub fn volume_saved(&mut self, vol: &str, began: Time) {
        for file in self.files.iter_mut().filter(|f| f.vol == vol) {
            if file.content < began {
                file.content = 0;
            }
            if file.name < began {
                file.name = 0;
            }
        }
        self.files.retain(|f| f.content != 0 || f.name != 0);
    }

    /// Collects the guests without a program name into `out` (cleared first) without allocs once warm.
    pub fn nameless_into(&self, out: &mut Vec<Binding>) {
        out.clear();
        for file in self.files.iter().filter(|f| f.program.is_none()) {
            if !out.contains(&file.guest) {
                out.push(file.guest);
            }
        }
    }

    /// The guests whose program has no name in the list yet.
    pub fn nameless(&self) -> Vec<Binding> {
        let mut guests = Vec::new();
        self.nameless_into(&mut guests);
        guests
    }

    /// Keeps the name of a program, because it can end before a crash.
    pub fn name(&mut self, guest: Binding, program: &str) {
        for file in self
            .files
            .iter_mut()
            .filter(|f| f.guest == guest && f.program.is_none())
        {
            file.program = Some(program.into());
        }
    }

    /// Drains potentially lost changes into `out` (cleared first), deduplicating per program.
    pub fn take_lost_into(&mut self, crash: impl Fn(&str) -> Option<Time>, out: &mut Vec<Loss>) {
        out.clear();
        let mut last = [0 as Time; MAX_FILES * 4];
        let mut extra_last: Vec<Time> = Vec::new();
        let mut keep = 0usize;
        let len = self.files.len();
        for read in 0..len {
            let lost = {
                let file = &self.files[read];
                crash(&file.vol).is_some_and(|crash| file.is_lost(crash))
            };
            if !lost {
                if keep != read {
                    self.files.swap(keep, read);
                }
                keep += 1;
                continue;
            }
            let file = &mut self.files[read];
            let guest = file.guest;
            let changed = file.content.max(file.name);
            let program = file.program.take();
            let vol = core::mem::take(&mut file.vol);
            let path = core::mem::take(&mut file.path);
            let same = |l: &Loss| l.guest == guest || (l.program.is_some() && l.program == program);
            if let Some(at) = out.iter().position(same) {
                let prev = if at < last.len() {
                    last[at]
                } else {
                    extra_last[at - last.len()]
                };
                if changed > prev {
                    if at < last.len() {
                        last[at] = changed;
                    } else {
                        extra_last[at - last.len()] = changed;
                    }
                    let slot = &mut out[at];
                    slot.guest = guest;
                    slot.program = program;
                    slot.vol = vol;
                    slot.path = path;
                    slot.more_files = true;
                } else {
                    out[at].more_files = true;
                }
            } else {
                let at = out.len();
                if at < last.len() {
                    last[at] = changed;
                } else {
                    extra_last.push(changed);
                }
                out.push(Loss {
                    guest,
                    program,
                    vol,
                    path,
                    more_files: false,
                });
            }
        }
        self.files.truncate(keep);
    }

    /// Takes the changes that can be gone. `crash` gives the time of the last crash for a volume. Each
    /// program is in the answer once, also when it ran two times.
    pub fn take_lost(&mut self, crash: impl Fn(&str) -> Option<Time>) -> Vec<Loss> {
        let mut losses = Vec::new();
        self.take_lost_into(crash, &mut losses);
        losses
    }
}
