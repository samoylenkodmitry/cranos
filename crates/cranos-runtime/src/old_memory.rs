#![forbid(unsafe_code)]
//! The question about saved memory that this computer cannot open.
//!
//! Each closed copy names its main key, see [`crate::sealed::key_id`]. The person can have removed `LOCK.KEY` with
//! another system, or `STORE.KEY` is gone. Then this computer does not have the key, but the copy can still hold
//! the text of a person. So CranOS deletes nothing by itself. It asks for the password from before, see
//! [`crate::store_keys::Keys::typed_old`], or for the word to delete the copies.
//!
//! The desktop asks one time after the start of the computer, for all programs together. A program without its key
//! does not start. Its start brings the question again, for this program alone. No answer means "Later". Nothing
//! is deleted without a second question.

use alloc::string::String;
use alloc::vec::Vec;

/// A program whose copy has no key here.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Kept {
    /// The name of the copy.
    pub name: String,
    /// The name for a person. `None`: the program is not installed any more, or CranOS cannot read the list.
    pub label: Option<String>,
    /// A password from before opens the copy.
    pub has_password: bool,
    /// The program has a home that stays.
    pub has_files: bool,
}

/// A start that waits for the answer.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Start {
    /// The name of the copy.
    pub name: String,
    /// The program in the catalog.
    pub program: String,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Answer {
    TypePassword,
    /// Opens the second question.
    Delete,
    /// The answer to the second question.
    Sure,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Question {
    pub programs: Vec<Kept>,
    pub starts: Vec<Start>,
    /// The second question, before the copies go away.
    pub is_second: bool,
}

/// What the desktop does next.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Next {
    Ask(Question),
    /// The keys are here now. The programs of [`Start::program`] can start.
    Start(Vec<String>),
}

/// What an answer does.
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Act {
    /// Opens the page for the password.
    ShowPassword,
    Ask(Question),
    /// Deletes these copies and then starts these programs.
    Delete {
        names: Vec<String>,
        starts: Vec<String>,
    },
}

/// The state since the start of the computer.
#[derive(Default)]
pub struct OldMemory {
    seen: bool,
    starts: Vec<Start>,
    typing: bool,
}

impl OldMemory {
    pub const fn new() -> Self {
        Self {
            seen: false,
            starts: Vec::new(),
            typing: false,
        }
    }

    /// A program did not start, because its copy has no key here.
    pub fn start_waits(&mut self, start: Start) {
        self.starts.retain(|one| one.name != start.name);
        self.starts.push(start);
    }

    /// A start can fail while the question about its program is already open. Returns true for a change.
    pub fn join(&mut self, question: &mut Question) -> bool {
        let before = question.starts.len();
        let mut i = 0;
        while i < self.starts.len() {
            if question
                .programs
                .iter()
                .any(|one| one.name == self.starts[i].name)
            {
                let moved = self.starts.remove(i);
                question.starts.push(moved);
            } else {
                i += 1;
            }
        }
        question.starts.len() > before
    }

    /// [`Self::next`] can have something to do.
    pub fn is_due(&self) -> bool {
        !self.seen || !self.starts.is_empty() || self.typing
    }

    /// The desktop calls this while no other question and no page for a password is open. `kept`: all copies
    /// without a key.
    pub fn next(&mut self, mut kept: Vec<Kept>) -> Option<Next> {
        let is_kept = |name: &str| kept.iter().any(|one| one.name == name);
        let is_typed = core::mem::take(&mut self.typing);
        let mut free: Vec<String> = Vec::new();
        if is_typed {
            for start in self.starts.drain(..) {
                if !is_kept(&start.name) {
                    free.push(start.program);
                }
            }
            if !free.is_empty() {
                return Some(Next::Start(free));
            }
            return None;
        }
        let mut i = 0;
        while i < self.starts.len() {
            if !is_kept(&self.starts[i].name) {
                let start = self.starts.remove(i);
                free.push(start.program);
            } else {
                i += 1;
            }
        }
        // Keep waiting programs in `self.starts` untouched; the remaining `free` ones start now.
        if !free.is_empty() {
            return Some(Next::Start(free));
        }
        let starts = core::mem::take(&mut self.starts);
        if self.seen {
            kept.retain(|one| starts.iter().any(|start| start.name == one.name));
        }
        (!kept.is_empty()).then_some(Next::Ask(Question {
            programs: kept,
            starts,
            is_second: false,
        }))
    }

    /// The person saw the question. It comes again only with the start of such a program.
    pub fn was_seen(&mut self) {
        self.seen = true;
    }

    /// `is_kept`: the copy with this name has no key now. A key can come while the question is open.
    pub fn answer(
        &mut self,
        question: Question,
        answer: Answer,
        is_kept: impl Fn(&str) -> bool,
    ) -> Act {
        self.seen = true;
        match answer {
            Answer::TypePassword => {
                self.typing = true;
                self.starts.extend(question.starts);
                Act::ShowPassword
            }
            Answer::Delete => Act::Ask(Question {
                is_second: true,
                ..question
            }),
            Answer::Sure => {
                let mut names = Vec::with_capacity(question.programs.len());
                for one in question.programs {
                    if is_kept(&one.name) {
                        names.push(one.name);
                    }
                }
                let mut starts = Vec::with_capacity(question.starts.len());
                for start in question.starts {
                    starts.push(start.program);
                }
                Act::Delete { names, starts }
            }
        }
    }
}

const MOST_NAMES: usize = 4;

fn append_names<'a>(programs: impl Iterator<Item = &'a Kept>, out: &mut String) {
    let mut known_labels: [&str; MOST_NAMES] = [""; MOST_NAMES];
    let mut known_total = 0usize;
    let mut unknown_total = 0usize;
    for one in programs {
        if let Some(label) = one.label.as_deref() {
            if known_total < MOST_NAMES {
                known_labels[known_total] = label;
            }
            known_total += 1;
        } else {
            unknown_total += 1;
        }
    }
    let shown = known_total.min(MOST_NAMES);
    let more = known_total.saturating_sub(MOST_NAMES);
    let total_items = shown + usize::from(more > 0) + usize::from(unknown_total > 0);
    if total_items == 0 {
        return;
    }
    let mut emitted = 0usize;
    let push_sep = |emitted: &mut usize, out: &mut String| {
        if *emitted > 0 {
            out.push_str(if *emitted + 1 == total_items {
                " and "
            } else {
                ", "
            });
        }
        *emitted += 1;
    };
    for &label in &known_labels[..shown] {
        push_sep(&mut emitted, out);
        out.push_str(label);
    }
    if more > 0 {
        push_sep(&mut emitted, out);
        if more == 1 {
            out.push_str("1 more program");
        } else {
            crate::notices::push_u64_dec(out, more as u64);
            out.push_str(" more programs");
        }
    }
    if unknown_total == 1 {
        push_sep(&mut emitted, out);
        out.push_str("a program that CranOS does not know");
    } else if unknown_total > 1 {
        push_sep(&mut emitted, out);
        crate::notices::push_u64_dec(out, unknown_total as u64);
        out.push_str(" programs that CranOS does not know");
    }
}

/// Appends the formatted program names into `out`, clearing and reusing `out`'s allocation.
pub fn write_names_into<'a>(programs: impl Iterator<Item = &'a Kept>, out: &mut String) {
    out.clear();
    append_names(programs, out);
}

/// The names in one line, for example "Notes, Files and 2 more programs".
pub fn names<'a>(programs: impl Iterator<Item = &'a Kept>) -> String {
    let mut out = String::new();
    append_names(programs, &mut out);
    out
}

impl Question {
    /// The question from Settings, about all programs.
    pub fn about_all(programs: Vec<Kept>) -> Self {
        Self {
            programs,
            starts: Vec::new(),
            is_second: false,
        }
    }

    /// A password from before can open at least one copy.
    pub fn has_password(&self) -> bool {
        self.programs.iter().any(|one| one.has_password)
    }

    fn is_start(&self) -> bool {
        !self.starts.is_empty() && self.programs.len() == 1
    }

    /// Writes the question title directly into `out`, reusing existing capacity.
    pub fn write_title_into(&self, out: &mut String) {
        out.clear();
        out.reserve(64);
        if self.is_second {
            out.push_str("Delete the saved memory of ");
            append_names(self.programs.iter(), out);
            out.push('?');
        } else {
            out.push_str("CranOS cannot open the saved memory of ");
            append_names(self.programs.iter(), out);
        }
    }

    pub fn title(&self) -> String {
        let mut out = String::new();
        self.write_title_into(&mut out);
        out
    }

    /// Writes the question body text directly into `out`, reusing existing capacity.
    pub fn write_text_into(&self, out: &mut String) {
        out.clear();
        let one = self.programs.len() == 1;
        if self.is_second {
            out.reserve(96);
            out.push_str("Nobody can bring this memory back. ");
            out.push_str(if one {
                "The program starts new."
            } else {
                "The programs start new."
            });
            let files = match self.programs.iter().filter(|one| one.has_files).count() {
                0 => "",
                count if count == self.programs.len() && one => " Its files stay.",
                count if count == self.programs.len() => " Their files stay.",
                _ => " The files in the homes stay.",
            };
            out.push_str(files);
            return;
        }
        if !self.has_password() {
            out.push_str("The file EFI/cranos/STORE.KEY with its key is gone. No password opens this memory.");
            return;
        }
        let mut lost = self
            .programs
            .iter()
            .filter(|one| !one.has_password)
            .peekable();
        if lost.peek().is_none() {
            out.push_str("It needs the password that this computer had before.");
        } else {
            out.reserve(160);
            out.push_str("It needs the password that this computer had before. The key for ");
            append_names(lost, out);
            out.push_str(" is gone, and no password opens this memory.");
        }
    }

    pub fn text(&self) -> String {
        let mut out = String::new();
        self.write_text_into(&mut out);
        out
    }

    /// The button that leads to the second question, or that is its answer.
    pub fn delete_button(&self) -> &'static str {
        match (self.is_start(), self.is_second) {
            (true, false) => "Start New…",
            (true, true) => "Start New",
            (false, false) => "Delete Memory…",
            (false, true) => "Delete Memory",
        }
    }
}
