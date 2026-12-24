//! Messages for the person. Programs in guests send them, and the desktop has its own. One list
//! keeps the last ones.
//!
//! Every text of a program is untrusted. It has a limit, it cannot turn the line around, and it
//! stands below the name that the desktop knows. The list shows a link in a text as plain letters.

use alloc::{collections::VecDeque, string::String, vec::Vec};

use crate::guest_request::{
    ANSWER_NOT_ALLOWED, ANSWER_TAKEN, ANSWER_TOO_MANY, ANSWER_UNKNOWN, FIELD_LAUNCH, FIELD_PICTURE,
    FIELD_TEXT, FIELD_TITLE, Frame, KIND_NOTICE, KIND_NOTICE_ASK, KIND_NOTICE_BACK, Limit,
};
use crate::surface::Binding;

pub const MAX_TITLE_LETTERS: usize = 100;
pub const MAX_TEXT_LETTERS: usize = 500;
const MAX_TEXT_LINES: usize = 8;
/// The guest makes a larger picture smaller before it sends it.
pub const MAX_PICTURE_SIDE: usize = 96;

/// Messages that wait for the desktop.
const MAX_WAITING: usize = 32;
const MAX_WAITING_OF_ONE: usize = 8;
const MAX_SENDERS: usize = 64;
const MESSAGE_LIMIT: Limit = Limit::new(2_000_000_000, 6);

const MAX_KEPT: usize = 60;
const MAX_KEPT_OF_ONE: usize = 20;
pub const MAX_BANNERS: usize = 3;
pub const BANNER_NS: u64 = 7_000_000_000;
/// A message about a disk needs an action of the person.
const DISK_BANNER_NS: u64 = 20_000_000_000;
/// A person who just started the computer looks at other things first.
pub const QUESTION_NS: u64 = 15_000_000_000;
/// A banner appears below the pointer of a person who clicks something else.
const EARLY_CLICK_NS: u64 = 500_000_000;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Picture {
    pub width: u32,
    pub height: u32,
    pub rgba: Vec<u8>,
}

impl Picture {
    fn decode(bytes: &[u8]) -> Option<Self> {
        let [w0, w1, h0, h1, rgba @ ..] = bytes else { return None };
        let (width, height) = (u16::from_le_bytes([*w0, *w1]) as usize, u16::from_le_bytes([*h0, *h1]) as usize);
        let sides = 1..=MAX_PICTURE_SIDE;
        let valid = sides.contains(&width) && sides.contains(&height) && rgba.len() == width * height * 4;
        valid.then(|| Self { width: width as u32, height: height as u32, rgba: rgba.to_vec() })
    }
}

/// A message of a program after the check of its form.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Message {
    pub guest: Binding,
    /// The guest claims this number. The desktop looks for the program with this number.
    pub launch_id: u32,
    /// The guest chooses this number.
    pub number: u32,
    pub title: String,
    pub text: String,
    pub picture: Option<Picture>,
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum Request {
    Show(Message),
    TakeBack { guest: Binding, number: u32 },
}

impl Request {
    pub fn guest(&self) -> Binding {
        match self {
            Self::Show(message) => message.guest,
            Self::TakeBack { guest, .. } => *guest,
        }
    }
}

/// Takes the messages of all guests. A guest can send faster than the desktop reads.
pub struct Door {
    senders: Vec<(Binding, Limit)>,
    waiting: VecDeque<Request>,
}

impl Door {
    pub const fn new() -> Self {
        Self { senders: Vec::new(), waiting: VecDeque::new() }
    }

    /// Takes a frame and returns the answer for the guest.
    pub fn receive(&mut self, guest: Binding, frame: &Frame, now_ns: u64) -> u64 {
        match frame.kind {
            KIND_NOTICE_ASK => return ANSWER_TAKEN,
            KIND_NOTICE | KIND_NOTICE_BACK => {}
            _ => return ANSWER_UNKNOWN,
        }
        let of_one = self.waiting.iter().filter(|r| r.guest() == guest).count();
        if self.waiting.len() >= MAX_WAITING || of_one >= MAX_WAITING_OF_ONE {
            return ANSWER_TOO_MANY;
        }
        let request = if frame.kind == KIND_NOTICE_BACK {
            Request::TakeBack { guest, number: frame.number }
        } else {
            if !self.limit(guest).allow(now_ns) {
                return ANSWER_TOO_MANY;
            }
            match message(guest, frame) {
                Some(message) => Request::Show(message),
                None => return ANSWER_NOT_ALLOWED,
            }
        };
        self.waiting.push_back(request);
        ANSWER_TAKEN
    }

    pub fn take(&mut self) -> Option<Request> {
        self.waiting.pop_front()
    }

    fn limit(&mut self, guest: Binding) -> &mut Limit {
        let at = self.senders.iter().position(|(id, _)| *id == guest).unwrap_or_else(|| {
            if self.senders.len() >= MAX_SENDERS {
                self.senders.remove(0);
            }
            self.senders.push((guest, MESSAGE_LIMIT));
            self.senders.len() - 1
        });
        &mut self.senders[at].1
    }
}

impl Default for Door {
    fn default() -> Self {
        Self::new()
    }
}

fn message(guest: Binding, frame: &Frame) -> Option<Message> {
    let text = |tag| String::from_utf8_lossy(frame.bytes(tag).unwrap_or_default());
    let launch_id = match frame.bytes(FIELD_LAUNCH) {
        Some(bytes) => u32::from_le_bytes(bytes.try_into().ok()?),
        None => 0,
    };
    let picture = match frame.bytes(FIELD_PICTURE) {
        Some(bytes) => Some(Picture::decode(bytes)?),
        None => None,
    };
    let title = plain(&text(FIELD_TITLE), MAX_TITLE_LETTERS, 1);
    let text = plain(&text(FIELD_TEXT), MAX_TEXT_LETTERS, MAX_TEXT_LINES);
    let empty = title.is_empty() && text.is_empty();
    (!empty).then_some(Message { guest, launch_id, number: frame.number, title, text, picture })
}

/// Returns the text without marks, control characters and characters that change the direction of
/// the line. A longer text ends with "…".
pub fn plain(raw: &str, max_letters: usize, max_lines: usize) -> String {
    let (mut out, mut letters, mut lines) = (String::new(), 0, 1);
    let mut rest = raw.trim();
    // A long run of removed characters must not cost time.
    for _ in 0..4 * max_letters.max(64) {
        let Some((c, after)) = next_letter(rest) else { return trimmed(out) };
        rest = after;
        let c = match c {
            Some('\n') if lines < max_lines && !out.ends_with('\n') => {
                lines += 1;
                out.truncate(out.trim_end().len());
                '\n'
            }
            Some(c) if c.is_whitespace() => {
                if out.is_empty() || out.ends_with([' ', '\n']) {
                    continue;
                }
                ' '
            }
            Some(c) => c,
            None => continue,
        };
        if letters == max_letters {
            break;
        }
        letters += 1;
        out.push(c);
    }
    let mut out = trimmed(out);
    out.push('…');
    out
}

fn trimmed(mut text: String) -> String {
    text.truncate(text.trim_end().len());
    text
}

/// Splits the first letter from a text with marks. `None` in the first place means that the letter
/// is no text.
fn next_letter(text: &str) -> Option<(Option<char>, &str)> {
    const MARKS: [&str; 6] = ["b", "i", "u", "a", "img", "br"];
    const NAMES: [(&str, char); 5] =
        [("&amp;", '&'), ("&lt;", '<'), ("&gt;", '>'), ("&quot;", '"'), ("&apos;", '\'')];
    let first = text.chars().next()?;
    let after = &text[first.len_utf8()..];
    match first {
        '<' => {
            let name = after.trim_start_matches('/');
            let end = name.find(|c: char| !c.is_ascii_alphanumeric()).unwrap_or(name.len());
            if MARKS.iter().any(|m| name[..end].eq_ignore_ascii_case(m))
                && let Some(close) = after.find('>')
            {
                return Some((None, &after[close + 1..]));
            }
        }
        '&' => {
            if let Some((name, letter)) = NAMES.iter().find(|(name, _)| text.starts_with(name)) {
                return Some((Some(*letter), &text[name.len()..]));
            }
        }
        _ => {}
    }
    let turns = matches!(first, '\u{200e}' | '\u{200f}' | '\u{061c}' | '\u{202a}'..='\u{202e}' | '\u{2066}'..='\u{2069}');
    let hidden = turns || first == '\u{feff}' || (first.is_control() && !first.is_whitespace());
    Some(((!hidden).then_some(first), after))
}

/// The sender of a message in the list.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Source {
    Desktop,
    Program { guest: Binding, launch_id: u32, number: u32 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Notice {
    pub id: u64,
    pub source: Source,
    /// The name of the program. It comes from the desktop.
    pub name: String,
    pub title: String,
    pub text: String,
    pub picture: Option<Picture>,
    /// A button opens Files at this folder. It is empty when the message has no button.
    pub folder: String,
    /// The tag of the setting that a click opens.
    pub setting: Option<&'static str>,
    pub at_ns: u64,
    /// The end of the banner. 0 means that the message has no banner.
    banner_until_ns: u64,
    /// Nobody saw this message of the desktop yet.
    missed: bool,
}

impl Notice {
    /// Returns `false` for a click that the person aimed at the place before the banner came.
    pub fn takes_click(&self, now_ns: u64) -> bool {
        now_ns.saturating_sub(self.at_ns) >= EARLY_CLICK_NS
    }
}

/// The last messages. It lives in memory only.
pub struct NoticeList {
    kept: VecDeque<Notice>,
    next: u64,
    /// The person saw all messages before this one.
    seen: u64,
}

impl Default for NoticeList {
    fn default() -> Self {
        Self::new()
    }
}

impl NoticeList {
    pub const fn new() -> Self {
        Self { kept: VecDeque::new(), next: 1, seen: 1 }
    }

    /// Keeps a message of the desktop. The desktop shows its own banner.
    pub fn add_own(&mut self, text: &str, now_ns: u64, missed: bool) {
        let text = plain(text, MAX_TEXT_LETTERS, MAX_TEXT_LINES);
        if text.is_empty() {
            return;
        }
        let same = |n: &Notice| n.source == Source::Desktop && n.text == text;
        if self.kept.back().is_some_and(same) {
            self.kept.pop_back();
        }
        self.make_room(|n| n.source == Source::Desktop);
        self.push(Source::Desktop, String::from("CranOS"), String::new(), text, None, now_ns, 0);
        if let Some(notice) = self.kept.back_mut() {
            notice.missed = missed;
        }
    }

    /// Keeps a message of the desktop about a disk and shows its banner. `folder` is the disk.
    pub fn add_disk(&mut self, title: String, text: String, folder: String, now_ns: u64) {
        self.make_room(|n| n.source == Source::Desktop);
        let until = now_ns.saturating_add(DISK_BANNER_NS);
        self.push(Source::Desktop, String::from("CranOS"), title, text, None, now_ns, until);
        if let Some(notice) = self.kept.back_mut() {
            // It needs an action, so the bell counts it until the person opens the list.
            (notice.folder, notice.missed) = (folder, true);
        }
    }

    /// Asks the person to look at a setting. The banner stays longer than one of a program. A click opens
    /// the setting. The message counts as new until the person opens the list.
    pub fn ask(&mut self, text: &str, setting: &'static str, now_ns: u64) {
        self.answered(setting);
        self.make_room(|n| n.source == Source::Desktop);
        let until = now_ns.saturating_add(QUESTION_NS);
        self.push(Source::Desktop, String::from("CranOS"), String::new(), String::from(text), None, now_ns, until);
        if let Some(notice) = self.kept.back_mut() {
            (notice.setting, notice.missed) = (Some(setting), true);
        }
    }

    /// The setting has a value now, so the question for it goes.
    pub fn answered(&mut self, setting: &str) -> bool {
        let before = self.kept.len();
        self.kept.retain(|n| n.setting != Some(setting));
        self.kept.len() < before
    }

    /// Keeps a message of a program. `name` comes from the desktop. A `quiet` program gets no banner.
    pub fn add(&mut self, message: Message, name: String, quiet: bool, now_ns: u64) {
        let Message { guest, launch_id, number, title, text, picture } = message;
        self.take_back(guest, number);
        self.make_room(|n| matches!(n.source, Source::Program { guest: g, .. } if g == guest));
        let until = if quiet { 0 } else { now_ns.saturating_add(BANNER_NS) };
        self.push(Source::Program { guest, launch_id, number }, name, title, text, picture, now_ns, until);
    }

    /// One sender cannot push the messages of the others out of the list.
    fn make_room(&mut self, of_one: impl Fn(&Notice) -> bool) {
        if self.kept.iter().filter(|n| of_one(n)).count() >= MAX_KEPT_OF_ONE
            && let Some(oldest) = self.kept.iter().position(of_one)
        {
            self.kept.remove(oldest);
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn push(
        &mut self,
        source: Source,
        name: String,
        title: String,
        text: String,
        picture: Option<Picture>,
        at_ns: u64,
        banner_until_ns: u64,
    ) {
        if self.kept.len() >= MAX_KEPT {
            self.kept.pop_front();
        }
        let (id, setting, folder, missed) = (self.next, None, String::new(), false);
        self.kept.push_back(Notice {
            id, source, name, title, text, picture, folder, setting, at_ns, banner_until_ns, missed,
        });
        self.next += 1;
    }

    /// The program takes a message back, for example after the person read the mail.
    pub fn take_back(&mut self, guest: Binding, number: u32) {
        self.kept.retain(|n| {
            !matches!(n.source, Source::Program { guest: g, number: m, .. } if g == guest && m == number)
        });
    }

    /// All messages. The last one comes first.
    pub fn recent(&self) -> impl Iterator<Item = &Notice> {
        self.kept.iter().rev()
    }

    pub fn find(&self, id: u64) -> Option<&Notice> {
        self.kept.iter().find(|n| n.id == id)
    }

    /// The last messages that still have a banner. A message about a disk comes first, because a program
    /// can lose the work of the person there.
    pub fn banners(&self) -> impl Iterator<Item = &Notice> {
        let shown = |disk: bool| self.recent().filter(move |n| n.banner_until_ns != 0 && n.folder.is_empty() != disk);
        shown(true).chain(shown(false)).take(MAX_BANNERS)
    }

    /// Ends old banners. Returns `true` when one ended.
    pub fn expire(&mut self, now_ns: u64) -> bool {
        let mut changed = false;
        for n in self.kept.iter_mut().filter(|n| n.banner_until_ns != 0 && n.banner_until_ns <= now_ns) {
            n.banner_until_ns = 0;
            changed = true;
        }
        changed
    }

    pub fn end_banner(&mut self, id: u64) {
        if let Some(n) = self.kept.iter_mut().find(|n| n.id == id) {
            n.banner_until_ns = 0;
        }
    }

    /// Counts the new messages of programs, the questions and the messages about a disk. The person saw
    /// the other messages of the desktop.
    pub fn unseen(&self) -> usize {
        self.kept.iter().filter(|n| n.id >= self.seen && (n.source != Source::Desktop || n.missed)).count()
    }

    /// The person opens the list. The banners say nothing new after that.
    pub fn see_all(&mut self) {
        self.seen = self.next;
        self.expire(u64::MAX);
    }

    pub fn clear(&mut self) {
        self.kept.clear();
    }
}

/// The age of a message in words.
pub fn age(at_ns: u64, now_ns: u64) -> String {
    let minutes = now_ns.saturating_sub(at_ns) / 60_000_000_000;
    match minutes {
        0 => String::from("now"),
        1..=59 => alloc::format!("{minutes} min ago"),
        60..=1439 => alloc::format!("{} h ago", minutes / 60),
        1440..=2879 => String::from("1 day ago"),
        _ => alloc::format!("{} days ago", minutes / 1440),
    }
}
