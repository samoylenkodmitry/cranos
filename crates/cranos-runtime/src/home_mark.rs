//! A program continues from its saved memory only when nobody changed its home folder since then.
//!
//! The storage service watches each change, so it alone can answer this. The desktop gives each saved
//! memory a random number. The service forgets the number at the first change in the folder.
//!
//! 1. A close sends [`STEP_WATCH`] and waits for the reply. Only then the program gets the order to
//!    save its memory. Its own last changes are fine. A change by anybody else removes the number.
//! 2. The program stands still and the desktop copies its memory. [`STEP_KEEP`] goes to the service.
//!    From here on every change removes the number.
//! 3. The next start sends [`STEP_ASK`] before it touches the folder.
//!
//! Another system on this computer can use the volume between two starts of CranOS. The service then
//! compares the files with the state at the close. A program waits for this with a [`Question`].
//!
//! The service handles all requests of the desktop and of the programs in one order. So this order
//! alone decides whether a change came before or after the copy.

use alloc::string::String;
use alloc::vec::Vec;

use crate::notices::push_u64_dec;
use crate::storage_rpc::{RpcTicket, VfsMessage};
use crate::surface::Binding;
use crate::vfs_bridge::{STATUS_EAGAIN, STATUS_ENOENT, STATUS_ESTALE, STATUS_OK};

pub const STEP_ASK: u32 = 0;
pub const STEP_WATCH: u32 = 1;
pub const STEP_KEEP: u32 = 2;
pub const STEP_FORGET: u32 = 3;

/// A close does not wait longer for the storage service. The program ends without a number then.
pub const WATCH_NS: u64 = 1_000_000_000;

/// The person hears of a longer check of the files.
pub const CHECK_NS: u64 = 1_000_000_000;

/// The pause before the same question.
pub const ASK_AGAIN_NS: u64 = 5_000_000;

/// A folder on a volume of the storage service.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Folder {
    pub vol: String,
    /// Starts with the volume, like `/vol0/homes/app`.
    pub path: String,
}

/// One request to the storage service.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Request {
    pub step: u32,
    pub number: u64,
    /// The guest behind the request, see [`origin`].
    pub origin: u16,
    pub folder: Folder,
}

/// The number of a guest in a storage request. 0 is the desktop.
pub fn origin(id: Binding) -> u16 {
    if id.instance == 0 {
        0
    } else {
        (id.instance % 65_535) as u16 + 1
    }
}

/// The order to save the memory of the program on this surface.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Save {
    pub surface: u64,
    pub exit_after: bool,
}

#[derive(Debug, PartialEq, Eq)]
enum State {
    // No number, or one that the service does not have.
    None,
    Sending {
        number: u64,
        save: Save,
        ticket: RpcTicket,
        until_ns: u64,
    },
    Watched(u64),
    // The service did not watch the folder at the last try.
    Refused,
}

struct Home {
    id: Binding,
    folder: Folder,
    lasts: bool,
    state: State,
}

/// What a request to save a program needs first.
#[derive(Debug, PartialEq, Eq)]
pub enum Watch {
    /// The service gets this. [`Homes::sent`] takes its ticket.
    Send(Request),
    /// The answer for an earlier request is on its way. [`Homes::poll`] returns the order.
    Wait,
    /// Nothing. The order can go to the program.
    Ready,
}

/// What the copy of a program with a home folder is worth.
#[derive(Debug, PartialEq, Eq)]
pub enum Kept {
    /// The number goes into the copy and the request goes to the service.
    Valid(Request),
    /// Nobody watched the folder.
    Worthless,
}

/// The end of the wait for one watch.
#[derive(Debug, PartialEq, Eq)]
pub struct Watched {
    pub save: Save,
    /// The answer of the service. `None` came too late.
    pub status: Option<i16>,
    /// Nobody waits for the reply of this ticket any more.
    pub left: Option<RpcTicket>,
}

impl Watched {
    /// The service watches the folder, so a copy has a use.
    pub fn ok(&self) -> bool {
        self.status == Some(STATUS_OK)
    }
}

/// The running programs with a home folder.
#[derive(Default)]
pub struct Homes(Vec<Home>);

impl Homes {
    pub const fn new() -> Self {
        Self(Vec::new())
    }

    /// `lasts`: the volume of the folder still knows the numbers after a restart of the computer.
    pub fn open(&mut self, id: Binding, folder: Folder, lasts: bool) {
        self.0.push(Home {
            id,
            folder,
            lasts,
            state: State::None,
        });
    }

    /// False when a copy of this program is worthless after a restart. True for a program without a home
    /// folder.
    pub fn lasts(&self, surface: u64) -> bool {
        self.0.iter().all(|h| h.id.surface != surface || h.lasts)
    }

    /// The program ended. The service forgets a watch that led to no copy. Nobody waits for the reply
    /// of the ticket any more.
    pub fn close(&mut self, id: Binding) -> Option<(Request, Option<RpcTicket>)> {
        let i = self.0.iter().position(|h| h.id == id)?;
        let home = self.0.swap_remove(i);
        let (number, ticket) = match home.state {
            State::None | State::Refused => return None,
            State::Sending { number, ticket, .. } => (number, Some(ticket)),
            State::Watched(number) => (number, None),
        };
        Some((home.request(STEP_FORGET, number), ticket))
    }

    /// Starts to save the program on `save.surface`. A second click on the close button changes
    /// nothing.
    pub fn watch(&mut self, save: Save, number: u64) -> Watch {
        let Some(home) = self.0.iter_mut().find(|h| h.id.surface == save.surface) else {
            return Watch::Ready;
        };
        match &mut home.state {
            State::None | State::Refused => Watch::Send(home.request(STEP_WATCH, number)),
            State::Sending { save: first, .. } => {
                first.exit_after |= save.exit_after;
                Watch::Wait
            }
            State::Watched(_) => Watch::Ready,
        }
    }

    /// The request of [`Self::watch`] left. The answer comes from [`Self::poll`].
    pub fn sent(&mut self, save: Save, number: u64, ticket: RpcTicket, now_ns: u64) {
        if let Some(home) = self.0.iter_mut().find(|h| h.id.surface == save.surface) {
            let until_ns = now_ns.saturating_add(WATCH_NS);
            home.state = State::Sending {
                number,
                save,
                ticket,
                until_ns,
            };
        }
    }

    /// The request of [`Self::watch`] could not leave.
    pub fn refused(&mut self, surface: u64) {
        if let Some(home) = self.0.iter_mut().find(|h| h.id.surface == surface) {
            home.state = State::Refused;
        }
    }

    /// False after a refusal. True for a program without a home folder.
    pub fn can_watch(&self, surface: u64) -> bool {
        self.0
            .iter()
            .all(|h| h.id.surface != surface || h.state != State::Refused)
    }

    pub fn is_waiting(&self) -> bool {
        self.0
            .iter()
            .any(|h| matches!(h.state, State::Sending { .. }))
    }

    /// Collects completed or timed-out watches into `out` (cleared first) without allocating once `out` fits.
    pub fn poll_into(
        &mut self,
        now_ns: u64,
        mut answer: impl FnMut(RpcTicket) -> Option<i16>,
        out: &mut Vec<Watched>,
    ) {
        out.clear();
        for home in &mut self.0 {
            let State::Sending {
                number,
                save,
                ticket,
                until_ns,
            } = home.state
            else {
                continue;
            };
            let status = answer(ticket);
            if status.is_none() && now_ns < until_ns {
                continue;
            }
            let end = Watched {
                save,
                status,
                left: status.is_none().then_some(ticket),
            };
            home.state = if end.ok() {
                State::Watched(number)
            } else {
                State::Refused
            };
            out.push(end);
        }
    }

    /// Returns the watches with an answer and those that wait too long. `answer` looks for the status
    /// of one ticket. A watch without an answer in time is worthless, because a change can be ahead
    /// of it.
    pub fn poll(
        &mut self,
        now_ns: u64,
        answer: impl FnMut(RpcTicket) -> Option<i16>,
    ) -> Vec<Watched> {
        let mut ends = Vec::new();
        self.poll_into(now_ns, answer, &mut ends);
        ends
    }

    /// The program stands still and the desktop copies its memory. `None` is a program without a home
    /// folder.
    pub fn keep(&mut self, surface: u64) -> Option<Kept> {
        let home = self.0.iter_mut().find(|h| h.id.surface == surface)?;
        let State::Watched(number) = home.state else {
            return Some(Kept::Worthless);
        };
        home.state = State::None;
        Some(Kept::Valid(home.request(STEP_KEEP, number)))
    }
}

impl Home {
    fn request(&self, step: u32, number: u64) -> Request {
        let origin = if step == STEP_WATCH {
            origin(self.id)
        } else {
            0
        };
        Request {
            step,
            number,
            origin,
            folder: self.folder.clone(),
        }
    }
}

/// How a program with a home folder starts.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Start {
    /// From the copy with this number.
    Continue(u64),
    /// Without a copy.
    New,
    /// Somebody changed the folder after the copy.
    Changed,
    /// The service cannot tell whether a file changed.
    Stale,
    /// The storage service did not answer or it is too old.
    Unknown,
}

impl Start {
    /// `number` belongs to the saved copy. `answer` is the status of [`STEP_ASK`].
    pub fn decide(number: Option<u64>, answer: Option<i16>) -> Self {
        match (number, answer) {
            // An older CranOS saved copies without a number.
            (None | Some(0), _) => Self::New,
            (Some(number), Some(STATUS_OK)) => Self::Continue(number),
            (_, Some(STATUS_ENOENT)) => Self::Changed,
            (_, Some(STATUS_ESTALE)) => Self::Stale,
            _ => Self::Unknown,
        }
    }

    /// Formats any start notice for `label` into `out`, returning `true` when non-empty.
    pub fn notice_into(self, label: &str, out: &mut String) -> bool {
        out.clear();
        let suffix = match self {
            Self::Continue(_) | Self::New => return false,
            Self::Changed => " started fresh, because its files changed.",
            Self::Stale => " started fresh, because its files may have changed.",
            Self::Unknown => " started fresh. CranOS could not check its files.",
        };
        out.reserve(label.len() + suffix.len());
        out.push_str(label);
        out.push_str(suffix);
        true
    }

    /// The person loses text that was never saved, so CranOS says it.
    pub fn notice(self, label: &str) -> Option<String> {
        let mut out = String::new();
        self.notice_into(label, &mut out).then_some(out)
    }
}

/// Formats the directory comparison log line into `out`, returning `true` when entries > 0.
pub fn compared_into(label: &str, reply: &VfsMessage, out: &mut String) -> bool {
    out.clear();
    if reply.arg1 == 0 {
        return false;
    }
    out.reserve(label.len() + 64);
    out.push_str(label);
    out.push_str(": CranOS compared ");
    push_u64_dec(out, u64::from(reply.arg1));
    out.push_str(" entries of its home in ");
    push_u64_dec(out, reply.arg0 / 1000);
    out.push_str(" ms.");
    true
}

/// The line in the log after a comparison. `reply` has the time in microseconds and the number of entries.
pub fn compared(label: &str, reply: &VfsMessage) -> Option<String> {
    let mut out = String::new();
    compared_into(label, reply, &mut out).then_some(out)
}

/// The wait for an answer to [`STEP_ASK`]. It has no end, because a fresh start would lose the text of the
/// person.
pub struct Question {
    began_ns: u64,
    told: bool,
}

impl Question {
    pub fn new(now_ns: u64) -> Self {
        Self {
            began_ns: now_ns,
            told: false,
        }
    }

    /// The service still checks the files. The desktop asks again after [`ASK_AGAIN_NS`].
    pub fn goes_on(status: i16) -> bool {
        status == STATUS_EAGAIN
    }

    /// Formats the one-time wait notice for `label` into `out`, returning `true` if emitted.
    pub fn notice_into(&mut self, label: &str, now_ns: u64, out: &mut String) -> bool {
        out.clear();
        if self.told || now_ns.saturating_sub(self.began_ns) < CHECK_NS {
            return false;
        }
        self.told = true;
        out.reserve(label.len() + 50);
        out.push_str("CranOS checks the files of ");
        out.push_str(label);
        out.push_str(". It opens after that.");
        true
    }

    /// Tells the person once why the program does not open yet.
    pub fn notice(&mut self, label: &str, now_ns: u64) -> Option<String> {
        let mut out = String::new();
        self.notice_into(label, now_ns, &mut out).then_some(out)
    }
}
