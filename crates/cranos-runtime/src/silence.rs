//! A program that hangs must not come back from its memory, because it would hang again at each start.
//!
//! So the desktop asks the program before it keeps the memory of a closed one, and again after a start
//! from kept memory. The display program of the guest passes the question on: `xdg_wm_base.ping` for a
//! Wayland program and `_NET_WM_PING` for an X11 program. A program without this protocol counts as
//! answering, and so does a guest with an older display program. These guests get no question at all.
//!
//! Without an answer in time the person decides. An answer that comes later takes the panel away, and
//! the close goes on.

use alloc::string::String;
use alloc::vec::Vec;

use crate::session_end::{Goal, PASS_NS, View};

/// The time for the answer. A program that works for a longer time without a look at its window gets the
/// panel too, and the person can wait.
pub const ANSWER_NS: u64 = 4_000_000_000;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Why {
    /// A person closed the program, and CranOS wants to keep its memory.
    Close,
    /// The program came back from its kept memory.
    Start,
}

/// What the desktop knows about a guest with a question.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Seen {
    Gone,
    /// It has no window yet, or no window any more.
    NoWindow,
    Silent,
    Answered,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Next {
    /// Send the question.
    Ask,
    /// Go on with the close.
    Close,
}

#[derive(Clone, Copy, Debug)]
struct Question<I> {
    id: I,
    why: Why,
    // The time without an answer. `None`: the question is not on its way yet.
    waits_ns: Option<u64>,
}

impl<I> Question<I> {
    fn is_silent(&self) -> bool {
        self.waits_ns.is_some_and(|waits| waits >= ANSWER_NS)
    }
}

/// The open questions of all guests.
#[derive(Debug)]
pub struct Questions<I> {
    open: Vec<Question<I>>,
    seen_ns: u64,
}

impl<I> Default for Questions<I> {
    fn default() -> Self {
        Self::new()
    }
}

impl<I> Questions<I> {
    pub const fn new() -> Self {
        Self {
            open: Vec::new(),
            seen_ns: 0,
        }
    }
}

impl<I: Copy + PartialEq> Questions<I> {
    /// A close takes over the question after a start.
    pub fn ask(&mut self, id: I, why: Why) {
        match self.open.iter_mut().find(|question| question.id == id) {
            Some(question) if why == Why::Close => question.why = why,
            Some(_) => {}
            None => self.open.push(Question {
                id,
                why,
                waits_ns: None,
            }),
        }
    }

    /// The guest closes as soon as its program answers.
    pub fn closes(&self, id: I) -> bool {
        self.open
            .iter()
            .any(|question| question.id == id && question.why == Why::Close)
    }

    /// Works on the questions and writes steps into `out` (after clearing it), reusing `out`.
    pub fn update_into(
        &mut self,
        now: u64,
        mut look: impl FnMut(I) -> Seen,
        out: &mut Vec<(I, Next)>,
    ) {
        out.clear();
        // A desktop that stands still gives no guest time, so a longer pass says nothing.
        let passed = now.saturating_sub(self.seen_ns).min(PASS_NS);
        self.seen_ns = now;
        if self.open.is_empty() {
            return;
        }
        self.open.retain_mut(|question| {
            let (id, closes) = (question.id, question.why == Why::Close);
            match (look(id), &mut question.waits_ns) {
                (Seen::Gone, _) => return false,
                // The windows of a program from its kept memory can come back in more than one step. The
                // question starts again with the next window.
                (Seen::NoWindow, waits) if !closes => *waits = None,
                (Seen::Answered, Some(_)) | (Seen::NoWindow, _) => {
                    if closes {
                        out.push((id, Next::Close));
                    }
                    return false;
                }
                (_, waits @ None) => {
                    *waits = Some(0);
                    out.push((id, Next::Ask));
                }
                (_, Some(waits)) => *waits += passed,
            }
            true
        });
    }

    /// Works on the questions. The caller carries out the steps.
    pub fn update(&mut self, now: u64, look: impl Fn(I) -> Seen) -> Vec<(I, Next)> {
        let mut steps = Vec::new();
        self.update_into(now, look, &mut steps);
        steps
    }

    /// Appends programs that do not answer into `out` (after clearing it) without extra allocations.
    pub fn silent_into(&self, out: &mut Vec<(I, Why)>) {
        out.clear();
        for question in &self.open {
            if question.is_silent() {
                out.push((question.id, question.why));
            }
        }
    }

    /// The programs that do not answer. The person decides about them.
    pub fn silent(&self) -> impl Iterator<Item = (I, Why)> + '_ {
        self.open
            .iter()
            .filter(|question| question.is_silent())
            .map(|question| (question.id, question.why))
    }

    /// The person has decided. A program without a decision of the person has no panel.
    pub fn decide(&mut self, id: I) -> Option<Why> {
        let at = self
            .open
            .iter()
            .position(|question| question.id == id && question.is_silent())?;
        Some(self.open.remove(at).why)
    }
}

/// A guest shows its windows again in this time after a start from its kept memory.
pub const RETURN_NS: u64 = 3_000_000_000;

/// The windows of a guest at its close.
#[derive(Clone, Copy, Debug)]
pub struct Sight {
    /// The display program tells the exact number of its windows. An older one does not.
    pub counted: bool,
    /// A window is there. A window without a frame counts too, for example a splash screen.
    pub open: bool,
    /// The person has seen a picture of the program.
    pub drew: bool,
    /// The time since the guest came back from its memory.
    pub back_ns: Option<u64>,
}

impl Sight {
    /// The program has closed its windows. Its memory must not stay, because the next start would show
    /// nothing. A program that still opens its first window does not count.
    pub fn is_empty(&self) -> bool {
        self.counted && !self.open && self.back_ns.map_or(self.drew, |back| back >= RETURN_NS)
    }
}

/// The panel about a program that does not answer.
pub fn view(name: String, why: Why) -> View {
    let (line, anyway) = match why {
        Why::Close => (
            "It does not answer. End it or wait? The end loses its unsaved work.",
            "End",
        ),
        Why::Start => (
            "It came back from its kept memory and does not answer. Start it new or wait?",
            "Start New",
        ),
    };
    View {
        goal: Goal::Quit,
        title: name,
        lines: alloc::vec![line.into()],
        cancel: Some("Wait"),
        show: None,
        anyway: Some(anyway),
    }
}
