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

use alloc::format;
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
    Delete { names: Vec<String>, starts: Vec<String> },
}

/// The state since the start of the computer.
#[derive(Default)]
pub struct OldMemory {
    seen: bool,
    /// More than one program can start with the computer.
    starts: Vec<Start>,
    /// The page for the password is open.
    typing: bool,
}

impl OldMemory {
    pub const fn new() -> Self {
        Self { seen: false, starts: Vec::new(), typing: false }
    }

    /// A program did not start, because its copy has no key here.
    pub fn start_waits(&mut self, start: Start) {
        self.starts.retain(|one| one.name != start.name);
        self.starts.push(start);
    }

    /// A start can fail while the question about its program is already open. Returns true for a change.
    pub fn join(&mut self, question: &mut Question) -> bool {
        let (late, other): (Vec<_>, Vec<_>) = core::mem::take(&mut self.starts)
            .into_iter()
            .partition(|start| question.programs.iter().any(|one| one.name == start.name));
        self.starts = other;
        let before = question.starts.len();
        question.starts.extend(late);
        question.starts.len() > before
    }

    /// [`Self::next`] can have something to do.
    pub fn is_due(&self) -> bool {
        !self.seen || !self.starts.is_empty() || self.typing
    }

    /// The desktop calls this while no other question and no page for a password is open. `kept`: all copies
    /// without a key.
    pub fn next(&mut self, kept: Vec<Kept>) -> Option<Next> {
        let is_kept = |start: &Start| kept.iter().any(|one| one.name == start.name);
        let (waiting, free): (Vec<_>, Vec<_>) = core::mem::take(&mut self.starts).into_iter().partition(is_kept);
        let is_typed = core::mem::take(&mut self.typing);
        if !is_typed {
            self.starts = waiting;
        }
        // Otherwise the person did not type the password of the waiting programs. They stay closed.
        if !free.is_empty() {
            return Some(Next::Start(free.into_iter().map(|start| start.program).collect()));
        }
        if is_typed {
            return None;
        }
        let starts = core::mem::take(&mut self.starts);
        let mut programs = kept;
        if self.seen {
            programs.retain(|one| starts.iter().any(|start| start.name == one.name));
        }
        (!programs.is_empty()).then_some(Next::Ask(Question { programs, starts, is_second: false }))
    }

    /// The person saw the question. It comes again only with the start of such a program.
    pub fn was_seen(&mut self) {
        self.seen = true;
    }

    /// `is_kept`: the copy with this name has no key now. A key can come while the question is open.
    pub fn answer(&mut self, question: Question, answer: Answer, is_kept: impl Fn(&str) -> bool) -> Act {
        self.seen = true;
        match answer {
            Answer::TypePassword => {
                self.typing = true;
                self.starts.extend(question.starts);
                Act::ShowPassword
            }
            Answer::Delete => Act::Ask(Question { is_second: true, ..question }),
            Answer::Sure => Act::Delete {
                names: question.programs.into_iter().map(|one| one.name).filter(|name| is_kept(name)).collect(),
                starts: question.starts.into_iter().map(|start| start.program).collect(),
            },
        }
    }
}

const MOST_NAMES: usize = 4;

/// The names in one line, for example "Notes, Files and 2 more programs".
pub fn names<'a>(programs: impl Iterator<Item = &'a Kept>) -> String {
    let (known, unknown): (Vec<_>, Vec<_>) = programs.partition(|one| one.label.is_some());
    let mut parts: Vec<String> = known.iter().filter_map(|one| one.label.clone()).collect();
    let more = parts.len().saturating_sub(MOST_NAMES);
    if more > 0 {
        parts.truncate(MOST_NAMES);
        parts.push(if more == 1 { "1 more program".into() } else { format!("{more} more programs") });
    }
    match unknown.len() {
        0 => {}
        1 => parts.push("a program that CranOS does not know".into()),
        count => parts.push(format!("{count} programs that CranOS does not know")),
    }
    let last = parts.pop().unwrap_or_default();
    if parts.is_empty() { last } else { format!("{} and {last}", parts.join(", ")) }
}

impl Question {
    /// The question from Settings, about all programs.
    pub fn about_all(programs: Vec<Kept>) -> Self {
        Self { programs, starts: Vec::new(), is_second: false }
    }

    /// A password from before can open at least one copy.
    pub fn has_password(&self) -> bool {
        self.programs.iter().any(|one| one.has_password)
    }

    /// The question belongs to the start of one program.
    fn is_start(&self) -> bool {
        !self.starts.is_empty() && self.programs.len() == 1
    }

    pub fn title(&self) -> String {
        let names = names(self.programs.iter());
        if self.is_second {
            format!("Delete the saved memory of {names}?")
        } else {
            format!("CranOS cannot open the saved memory of {names}")
        }
    }

    pub fn text(&self) -> String {
        let one = self.programs.len() == 1;
        if self.is_second {
            let start = if one { "The program starts new." } else { "The programs start new." };
            let files = match self.programs.iter().filter(|one| one.has_files).count() {
                0 => "",
                count if count == self.programs.len() && one => " Its files stay.",
                count if count == self.programs.len() => " Their files stay.",
                _ => " The files in the homes stay.",
            };
            return format!("Nobody can bring this memory back. {start}{files}");
        }
        let lost = || self.programs.iter().filter(|one| !one.has_password);
        if !self.has_password() {
            return String::from("The file EFI/cranos/STORE.KEY with its key is gone. No password opens this memory.");
        }
        match lost().count() {
            0 => String::from("It needs the password that this computer had before."),
            _ => format!(
                "It needs the password that this computer had before. The key for {} is gone, and no password opens \
                 this memory.",
                names(lost())
            ),
        }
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
