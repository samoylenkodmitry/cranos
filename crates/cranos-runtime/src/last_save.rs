//! Brings the files of a program to the disk when it ends.
//!
//! The storage service answers a write when Linux has it in the memory. Linux writes it up to 30 s later, so
//! a power cut could take the last files of a closed program. The list here knows which volumes each guest
//! changed. An end asks for one sync of each of these volumes. One sync serves all ends before its start.
//!
//! Nothing waits for the sync: the window is gone, and the program can start again. CranOS shows the
//! program as running until the disk has its files.

use alloc::{string::String, vec::Vec};

use crate::surface::Binding;

/// The service gets the question again after this time.
pub const ASK_AGAIN_NS: u64 = 5_000_000;
/// A person hears of a disk that needs more time.
pub const LIMIT_NS: u64 = 60_000_000_000;

/// The answer to a request for a sync that did not reach the service.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Refusal {
    /// The volume opens or closes at the moment, or too many requests wait.
    Later,
    /// The service gave the volume back. It wrote all changes before that.
    Unmounted,
    /// An older service cannot do it.
    Unknown,
}

/// What the list needs from the storage service.
pub trait Service {
    type Ticket: Copy;
    /// Asks for all changes from before the first request with this number. The answer comes later.
    fn ask(&mut self, vol: &str, number: u64) -> Result<Self::Ticket, Refusal>;
    /// `Ok(false)` means that the service is not ready, so the same number asks again.
    fn answer(&mut self, ticket: Self::Ticket) -> Option<Result<bool, i16>>;
    /// Nobody waits for this answer any more.
    fn leave(&mut self, ticket: Self::Ticket);
    /// All changes of the volume from before this time can be gone after a crash of the service. The
    /// person hears of them from [`crate::unsaved_files`].
    fn lost_before(&mut self, vol: &str) -> u64;
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Outcome {
    /// The disk has the files.
    Saved,
    /// The disk refused changes. The number is the status of the service.
    Refused(i16),
    /// The disk is not ready after [`LIMIT_NS`].
    Late,
    /// The service crashed. The person has a message about the files already.
    Crashed,
    /// An older service cannot say it.
    Unknown,
}

/// The files of one ended program on one volume.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Saved {
    pub program: String,
    pub vol: String,
    /// CranOS started this program by itself, so no person waits for it.
    pub hidden: bool,
    pub took_ns: u64,
    /// The disk has all changes of the volume from before this time, after [`Outcome::Saved`].
    pub began_ns: u64,
    pub outcome: Outcome,
}

// A volume with changes of a running guest.
struct Change {
    guest: Binding,
    vol: String,
    last_ns: u64,
    // The disk refused an earlier sync, so a change of this guest can be gone.
    refused: Option<i16>,
}

struct End {
    guest: Binding,
    program: String,
    vol: String,
    hidden: bool,
    at_ns: u64,
}

struct Sync<T> {
    vol: String,
    number: u64,
    began_ns: u64,
    ticket: Option<T>,
    ask_ns: u64,
}

pub struct LastSaves<T> {
    changes: Vec<Change>,
    ends: Vec<End>,
    ends_scratch: Vec<End>,
    syncs: Vec<Sync<T>>,
    syncs_scratch: Vec<Sync<T>>,
    // The answers that need no sync.
    ready: Vec<Saved>,
    last_number: u64,
}

impl<T: Copy> LastSaves<T> {
    pub const fn new() -> Self {
        Self {
            changes: Vec::new(),
            ends: Vec::new(),
            ends_scratch: Vec::new(),
            syncs: Vec::new(),
            syncs_scratch: Vec::new(),
            ready: Vec::new(),
            last_number: 0,
        }
    }

    /// Returns the number of volumes with an in-flight flush/sync cycle.
    pub fn active_sync_count(&self) -> usize {
        self.syncs.len()
    }

    /// Returns the number of ended program entries still waiting for disk persistence.
    pub fn pending_end_count(&self) -> usize {
        self.ends.len()
    }

    /// The service has a request of this guest that changes the volume. Take the time after the request.
    pub fn changed(&mut self, guest: Binding, vol: &str, now_ns: u64) {
        match self
            .changes
            .iter_mut()
            .find(|c| c.guest == guest && c.vol == vol)
        {
            Some(change) => change.last_ns = now_ns,
            None => self.changes.push(Change {
                guest,
                vol: vol.into(),
                last_ns: now_ns,
                refused: None,
            }),
        }
    }

    /// One program of a shared guest ended. The other programs of the guest go on.
    pub fn program_ended(&mut self, guest: Binding, program: &str, hidden: bool, now_ns: u64) {
        for change in self.changes.iter().filter(|c| c.guest == guest) {
            let (program, vol) = (String::from(program), change.vol.clone());
            match change.refused {
                Some(status) => {
                    let outcome = Outcome::Refused(status);
                    self.ready.push(Saved {
                        program,
                        vol,
                        hidden,
                        took_ns: 0,
                        began_ns: now_ns,
                        outcome,
                    });
                }
                None => self.ends.push(End {
                    guest,
                    program,
                    vol,
                    hidden,
                    at_ns: now_ns,
                }),
            }
        }
    }

    /// The guest ended and sends no more requests. `programs` ran until now, or it is the guest itself. The
    /// end of an earlier program can wait for the same files.
    pub fn guest_ended(&mut self, guest: Binding, programs: &[String], hidden: bool, now_ns: u64) {
        let ends = &self.ends;
        self.changes.retain(|change| {
            let waits = |end: &End| {
                end.guest == guest && end.vol == change.vol && end.at_ns >= change.last_ns
            };
            change.guest != guest || !ends.iter().any(waits)
        });
        for program in programs {
            self.program_ended(guest, program, hidden, now_ns);
        }
        self.changes.retain(|change| change.guest != guest);
    }

    /// True until the disk has the files of the program.
    pub fn is_saving(&self, program: &str) -> bool {
        self.ends
            .iter()
            .any(|end| !end.hidden && end.program == program)
    }

    /// Appends the unique program names with files still syncing into `out` after clearing it (0 allocs when reused).
    pub fn programs_into<'a>(&'a self, out: &mut Vec<&'a str>) {
        out.clear();
        for end in &self.ends {
            let name = end.program.as_str();
            if !out.contains(&name) {
                out.push(name);
            }
        }
    }

    /// The programs with files on their way, each one once.
    pub fn programs(&self) -> Vec<&str> {
        let mut programs: Vec<&str> = Vec::with_capacity(self.ends.len());
        self.programs_into(&mut programs);
        programs
    }

    /// Returns true when [`Self::poll`] has work.
    pub fn is_busy(&self) -> bool {
        !self.ends.is_empty() || !self.ready.is_empty()
    }

    /// Polls in-flight syncs and appends any newly completed saves into `done` after clearing it,
    /// reusing internal scratch vectors and moving strings out without cloning.
    pub fn poll_into(
        &mut self,
        now_ns: u64,
        service: &mut impl Service<Ticket = T>,
        done: &mut Vec<Saved>,
    ) {
        done.clear();
        done.append(&mut self.ready);
        if self.ends.is_empty() && self.syncs.is_empty() {
            return;
        }
        for at in 0..self.ends.len() {
            let vol = &self.ends[at].vol;
            if !self.syncs.iter().any(|sync| sync.vol == *vol) {
                self.last_number += 1;
                let (vol, number) = (vol.clone(), self.last_number);
                self.syncs.push(Sync {
                    vol,
                    number,
                    began_ns: now_ns,
                    ticket: None,
                    ask_ns: now_ns,
                });
            }
        }
        self.syncs_scratch.clear();
        for mut sync in self.syncs.drain(..) {
            let lost_before = service.lost_before(&sync.vol);
            self.changes
                .retain(|change| change.vol != sync.vol || change.last_ns >= lost_before);
            finish_ends(
                &mut self.ends,
                &mut self.ends_scratch,
                &sync,
                lost_before,
                now_ns,
                Outcome::Crashed,
                done,
            );
            // Its proof holds for the files that were in the memory of this service.
            let outcome = if sync.began_ns < lost_before {
                Some(Outcome::Crashed)
            } else {
                step(&mut sync, now_ns, service)
            };
            let oldest = self
                .ends
                .iter()
                .filter(|end| end.vol == sync.vol)
                .map(|end| end.at_ns)
                .min();
            let outcome = match (outcome, oldest) {
                (None, Some(oldest)) if now_ns < oldest.saturating_add(LIMIT_NS) => {
                    self.syncs_scratch.push(sync);
                    continue;
                }
                (None, _) => Outcome::Late,
                (Some(outcome), _) => outcome,
            };
            if let Some(ticket) = sync.ticket {
                service.leave(ticket);
            }
            match outcome {
                Outcome::Saved => self
                    .changes
                    .retain(|c| c.vol != sync.vol || c.last_ns >= sync.began_ns),
                Outcome::Refused(status) => {
                    // The service hears of a lost write once. The file can belong to each of these guests.
                    self.changes
                        .iter_mut()
                        .filter(|c| c.vol == sync.vol)
                        .for_each(|c| c.refused = Some(status));
                }
                _ => {}
            }
            // An end after the start of this sync waits for the next one, unless that one could hide an error.
            let all = matches!(outcome, Outcome::Late | Outcome::Refused(_));
            let before = if all {
                u64::MAX
            } else {
                sync.began_ns.saturating_add(1)
            };
            if outcome != Outcome::Crashed {
                finish_ends(
                    &mut self.ends,
                    &mut self.ends_scratch,
                    &sync,
                    before,
                    now_ns,
                    outcome,
                    done,
                );
            }
        }
        core::mem::swap(&mut self.syncs, &mut self.syncs_scratch);
    }

    /// Sends the requests and takes the answers. Returns the programs that wait no longer.
    pub fn poll(&mut self, now_ns: u64, service: &mut impl Service<Ticket = T>) -> Vec<Saved> {
        let mut done = Vec::new();
        self.poll_into(now_ns, service, &mut done);
        done
    }
}

fn finish_ends<T>(
    ends: &mut Vec<End>,
    scratch: &mut Vec<End>,
    sync: &Sync<T>,
    before_ns: u64,
    now_ns: u64,
    outcome: Outcome,
    done: &mut Vec<Saved>,
) {
    scratch.clear();
    for end in ends.drain(..) {
        if end.vol == sync.vol && end.at_ns < before_ns {
            let took_ns = now_ns.saturating_sub(end.at_ns);
            done.push(Saved {
                program: end.program,
                vol: end.vol,
                hidden: end.hidden,
                took_ns,
                began_ns: sync.began_ns,
                outcome,
            });
        } else {
            scratch.push(end);
        }
    }
    core::mem::swap(ends, scratch);
}

impl<T: Copy> Default for LastSaves<T> {
    fn default() -> Self {
        Self::new()
    }
}

// Goes on with one sync. Returns `None` while it is not ready.
fn step<S: Service>(sync: &mut Sync<S::Ticket>, now_ns: u64, service: &mut S) -> Option<Outcome> {
    if let Some(ticket) = sync.ticket {
        let answer = service.answer(ticket)?;
        sync.ticket = None;
        match answer {
            Ok(true) => return Some(Outcome::Saved),
            Ok(false) => sync.ask_ns = now_ns + ASK_AGAIN_NS,
            Err(status) => return Some(Outcome::Refused(status)),
        }
    }
    if now_ns < sync.ask_ns {
        return None;
    }
    match service.ask(&sync.vol, sync.number) {
        Ok(ticket) => sync.ticket = Some(ticket),
        Err(Refusal::Later) => sync.ask_ns = now_ns + ASK_AGAIN_NS,
        Err(Refusal::Unmounted) => return Some(Outcome::Saved),
        Err(Refusal::Unknown) => return Some(Outcome::Unknown),
    }
    None
}
