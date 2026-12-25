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
    /// The time without an answer. `None`: the question is not on its way yet.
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
        Self { open: Vec::new(), seen_ns: 0 }
    }
}

impl<I: Copy + PartialEq> Questions<I> {
    /// A close takes over the question after a start.
    pub fn ask(&mut self, id: I, why: Why) {
        match self.open.iter_mut().find(|question| question.id == id) {
            Some(question) if why == Why::Close => question.why = why,
            Some(_) => {}
            None => self.open.push(Question { id, why, waits_ns: None }),
        }
    }

    /// The guest closes as soon as its program answers.
    pub fn closes(&self, id: I) -> bool {
        self.open.iter().any(|question| question.id == id && question.why == Why::Close)
    }

    /// Works on the questions. The caller carries out the steps.
    pub fn update(&mut self, now: u64, look: impl Fn(I) -> Seen) -> Vec<(I, Next)> {
        // A desktop that stands still gives no guest time, so a longer pass says nothing.
        let passed = now.saturating_sub(self.seen_ns).min(PASS_NS);
        self.seen_ns = now;
        let mut steps = Vec::new();
        self.open.retain_mut(|question| {
            let (id, closes) = (question.id, question.why == Why::Close);
            match (look(id), &mut question.waits_ns) {
                (Seen::Gone, _) => return false,
                // The windows of a program from its kept memory can come back in more than one step. The
                // question starts again with the next window.
                (Seen::NoWindow, waits) if !closes => *waits = None,
                (Seen::Answered, Some(_)) | (Seen::NoWindow, _) => {
                    steps.extend(closes.then_some((id, Next::Close)));
                    return false;
                }
                (_, waits @ None) => {
                    *waits = Some(0);
                    steps.push((id, Next::Ask));
                }
                (_, Some(waits)) => *waits += passed,
            }
            true
        });
        steps
    }

    /// The programs that do not answer. The person decides about them.
    pub fn silent(&self) -> impl Iterator<Item = (I, Why)> + '_ {
        self.open.iter().filter(|question| question.is_silent()).map(|question| (question.id, question.why))
    }

    /// The person has decided. A program without a decision of the person has no panel.
    pub fn decide(&mut self, id: I) -> Option<Why> {
        let at = self.open.iter().position(|question| question.id == id && question.is_silent())?;
        Some(self.open.remove(at).why)
    }
}

/// The panel about a program that does not answer.
pub fn view(name: String, why: Why) -> View {
    let (line, anyway) = match why {
        Why::Close => ("It does not answer. End it or wait? The end loses its unsaved work.", "End"),
        Why::Start => {
            ("It came back from its kept memory and does not answer. Start it new or wait?", "Start New")
        }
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
