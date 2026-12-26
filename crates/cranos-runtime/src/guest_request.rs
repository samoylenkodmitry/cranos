//! Requests that a guest sends to the desktop: open a link, show a message.
//!
//! The frame is the same for each kind of guest:
//!
//! ```text
//! 0  4  "GRQ1"
//! 4  2  version, 1
//! 6  2  kind
//! 8  4  number of the request, chosen by the guest
//! 12 4  length of the fields
//! 16    fields: tag u16, length u16, bytes
//! ```
//!
//! A Linux guest sends it with the hypercall of the clipboard. Each desktop with a clipboard knows
//! that number and refuses an unknown bundle without a side effect. An unknown number would stop
//! the guest. A Windows guest can carry the same bytes in a message of its agent.
//!
//! Everything in a frame comes from an untrusted program. The desktop names the sender itself.

use alloc::{collections::VecDeque, string::String, vec::Vec};
use core::fmt::Write;

use crate::intent::{IntentTarget, MediaType};
use crate::surface::Binding;

pub const MAGIC: [u8; 4] = *b"GRQ1";
pub const VERSION: u16 = 1;
pub const HEADER_BYTES: usize = 16;
/// Enough for an icon of 96 by 96 pixels and all texts.
pub const MAX_FRAME_BYTES: usize = 48 * 1024;
pub const MAX_LINK_BYTES: usize = 2048;

pub const KIND_LINK: u16 = 1;
/// A message for the person. See `notices.rs`. The same number replaces an earlier message.
pub const KIND_NOTICE: u16 = 2;
/// The program takes the message with this number back.
pub const KIND_NOTICE_BACK: u16 = 3;
/// Asks if this desktop shows messages. It has no fields.
pub const KIND_NOTICE_ASK: u16 = 4;

/// The address of a link.
pub const FIELD_ADDRESS: u16 = 1;
/// The number of the program in a guest with several programs, u32. The guest only claims it.
pub const FIELD_LAUNCH: u16 = 2;
pub const FIELD_TITLE: u16 = 3;
pub const FIELD_TEXT: u16 = 4;
/// Width u16, height u16, then RGBA bytes.
pub const FIELD_PICTURE: u16 = 5;

/// The answers to a frame. An old desktop gives `ANSWER_UNKNOWN` to every frame.
pub const ANSWER_TAKEN: u64 = 1;
pub const ANSWER_NOT_ALLOWED: u64 = 2;
pub const ANSWER_TOO_MANY: u64 = 3;
pub const ANSWER_UNKNOWN: u64 = u64::MAX;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Frame {
    pub kind: u16,
    pub number: u32,
    /// Unknown tags stay here. A newer guest can add one.
    pub fields: Vec<(u16, Vec<u8>)>,
}

/// Returns `true` for bytes that are a request and no bundle of the clipboard.
pub fn is_frame(raw: &[u8]) -> bool {
    raw.starts_with(&MAGIC)
}

const STACK_FIELDS: usize = 8;

/// Zero-copy borrowed view over an incoming `GRQ1` frame without cloning field payloads.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct FrameView<'a> {
    pub kind: u16,
    pub number: u32,
    inline: [(u16, &'a [u8]); STACK_FIELDS],
    inline_len: usize,
    overflow: Vec<(u16, &'a [u8])>,
}

impl<'a> FrameView<'a> {
    pub fn fields_len(&self) -> usize {
        self.inline_len + self.overflow.len()
    }

    pub fn bytes(&self, tag: u16) -> Option<&'a [u8]> {
        if let Some((_, bytes)) = self.inline[..self.inline_len]
            .iter()
            .find(|(t, _)| *t == tag)
        {
            return Some(*bytes);
        }
        self.overflow
            .iter()
            .find(|(t, _)| *t == tag)
            .map(|(_, bytes)| *bytes)
    }

    pub fn text(&self, tag: u16) -> Option<&'a str> {
        core::str::from_utf8(self.bytes(tag)?).ok()
    }

    pub fn iter(&self) -> impl Iterator<Item = (u16, &'a [u8])> + '_ {
        self.inline[..self.inline_len]
            .iter()
            .copied()
            .chain(self.overflow.iter().copied())
    }
}

impl Frame {
    /// Decodes a `GRQ1` frame into a zero-copy [`FrameView`] with zero heap allocations for <= 8 fields.
    pub fn parse_view(raw: &[u8]) -> Result<FrameView<'_>, &'static str> {
        if !is_frame(raw) || raw.len() < HEADER_BYTES || raw.len() > MAX_FRAME_BYTES {
            return Err("this is no request");
        }
        let u16_at = |at: usize| u16::from_le_bytes([raw[at], raw[at + 1]]);
        let u32_at =
            |at: usize| u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
        if u16_at(4) != VERSION {
            return Err("unknown version of a request");
        }
        if u32_at(12) as usize != raw.len() - HEADER_BYTES {
            return Err("the request has another length");
        }
        let mut inline = [(0u16, &[][..]); STACK_FIELDS];
        let mut inline_len = 0usize;
        let mut overflow = Vec::new();
        let mut at = HEADER_BYTES;
        while at < raw.len() {
            if raw.len() - at < 4 {
                return Err("a field is cut");
            }
            let (tag, len) = (u16_at(at), u16_at(at + 2) as usize);
            at += 4;
            let bytes = raw.get(at..at + len).ok_or("a field is cut")?;
            if inline[..inline_len].iter().any(|(t, _)| *t == tag)
                || overflow.iter().any(|(t, _)| *t == tag)
            {
                return Err("a field is there twice");
            }
            if inline_len < STACK_FIELDS {
                inline[inline_len] = (tag, bytes);
                inline_len += 1;
            } else {
                overflow.push((tag, bytes));
            }
            at += len;
        }
        Ok(FrameView {
            kind: u16_at(6),
            number: u32_at(8),
            inline,
            inline_len,
            overflow,
        })
    }

    pub fn decode(raw: &[u8]) -> Result<Self, &'static str> {
        let view = Self::parse_view(raw)?;
        let mut fields = Vec::with_capacity(view.fields_len());
        for (tag, bytes) in view.iter() {
            fields.push((tag, bytes.to_vec()));
        }
        Ok(Self {
            kind: view.kind,
            number: view.number,
            fields,
        })
    }

    /// Encodes `self` into `out`, clearing `out` first with zero heap allocations once `out` fits.
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        let mut total = HEADER_BYTES;
        for (_, bytes) in &self.fields {
            if bytes.len() > usize::from(u16::MAX) {
                return Err("a field is too long");
            }
            total = total
                .checked_add(4 + bytes.len())
                .ok_or("the request is too long")?;
        }
        if total > MAX_FRAME_BYTES {
            return Err("the request is too long");
        }
        out.clear();
        out.reserve(total);
        out.extend_from_slice(&MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&self.kind.to_le_bytes());
        out.extend_from_slice(&self.number.to_le_bytes());
        out.extend_from_slice(&((total - HEADER_BYTES) as u32).to_le_bytes());
        for (tag, bytes) in &self.fields {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&(bytes.len() as u16).to_le_bytes());
            out.extend_from_slice(bytes);
        }
        Ok(())
    }

    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = Vec::new();
        self.encode_into(&mut out)?;
        Ok(out)
    }

    pub fn bytes(&self, tag: u16) -> Option<&[u8]> {
        self.fields
            .iter()
            .find(|(t, _)| *t == tag)
            .map(|(_, bytes)| bytes.as_slice())
    }

    pub fn text(&self, tag: u16) -> Option<&str> {
        core::str::from_utf8(self.bytes(tag)?).ok()
    }
}

/// An address that a program may send to another program.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Link {
    pub media: MediaType,
    /// Printable ASCII without quotes, so a start script can hold it.
    pub address: String,
    /// The host of a page or the receiver of a mail. A person reads it before the whole address.
    pub place: String,
}

impl Link {
    /// Returns `true` for text that names a page or a mail and no file.
    pub fn is_link(text: &str) -> bool {
        ["http://", "https://", "mailto:"]
            .iter()
            .any(|scheme| text.starts_with(scheme))
    }

    pub fn parse(text: &str) -> Result<Self, &'static str> {
        if text.len() > MAX_LINK_BYTES {
            return Err("the address is too long");
        }
        if !text.bytes().all(|b| (0x21..0x7f).contains(&b)) {
            return Err("the address has a character that no address can have");
        }
        let (scheme, rest) = text.split_once(':').ok_or("the address has no scheme")?;
        let (media, scheme_lower, place) = if scheme.eq_ignore_ascii_case("http") {
            (MediaType::WebLink, "http", String::from(web_host(rest)?))
        } else if scheme.eq_ignore_ascii_case("https") {
            (MediaType::WebLink, "https", String::from(web_host(rest)?))
        } else if scheme.eq_ignore_ascii_case("mailto") {
            (MediaType::MailLink, "mailto", mail_receivers(rest)?)
        } else {
            return Err("only web and mail addresses can open in another program");
        };
        let extra = rest
            .bytes()
            .filter(|b| matches!(b, b'\'' | b'"' | b'\\' | b'`' | b'<' | b'>'))
            .count()
            * 2;
        let final_len = scheme_lower.len() + 1 + rest.len() + extra;
        if final_len > MAX_LINK_BYTES {
            return Err("the address is too long");
        }
        let mut address = String::with_capacity(final_len);
        address.push_str(scheme_lower);
        address.push(':');
        if extra == 0 {
            address.push_str(rest);
        } else {
            for b in rest.bytes() {
                match b {
                    b'\'' => address.push_str("%27"),
                    b'"' => address.push_str("%22"),
                    b'\\' => address.push_str("%5C"),
                    b'`' => address.push_str("%60"),
                    b'<' => address.push_str("%3C"),
                    b'>' => address.push_str("%3E"),
                    b => address.push(b as char),
                }
            }
        }
        Ok(Self {
            media,
            address,
            place,
        })
    }
}

fn web_host(rest: &str) -> Result<&str, &'static str> {
    let after = rest.strip_prefix("//").ok_or("the address has no host")?;
    let authority = &after[..after.find(['/', '?', '#']).unwrap_or(after.len())];
    // A browser reads "\" as "/". The person would see another host than the browser.
    if authority.contains('\\') {
        return Err("the host of the address is not clear");
    }
    let host = authority.rsplit('@').next().unwrap_or_default();
    if host.is_empty() || host.starts_with(':') {
        return Err("the address has no host");
    }
    Ok(host)
}

fn contains_ascii_ci(haystack: &str, needle: &[u8]) -> bool {
    haystack
        .as_bytes()
        .windows(needle.len())
        .any(|w| w.eq_ignore_ascii_case(needle))
}

// Replaces `%` with two digits by the letter of this code. Codes outside of printable ASCII stay.
fn plain_text_into(text: &str, out: &mut String) {
    out.clear();
    out.reserve(text.len());
    let mut rest = text;
    while let Some(at) = rest.find('%') {
        out.push_str(&rest[..at]);
        let code = rest
            .get(at + 1..at + 3)
            .and_then(|hex| u8::from_str_radix(hex, 16).ok());
        let (letter, len) = match code {
            Some(code) if (0x21..0x7f).contains(&code) => (code as char, 3),
            _ => ('%', 1),
        };
        out.push(letter);
        rest = &rest[at + len..];
    }
    out.push_str(rest);
}

// Returns the first receiver of a mail and the number of the others. A mail address can name more
// receivers behind the question mark, also as a copy that nobody else sees.
fn mail_receivers(rest: &str) -> Result<String, &'static str> {
    let (to, query) = rest.split_once('?').unwrap_or((rest, ""));
    // Behind a line break some mail programs read one more line of the head of the mail.
    let has_break = |text: &str| contains_ascii_ci(text, b"%0a") || contains_ascii_ci(text, b"%0d");
    let mut wrong = has_break(to);
    let mut first_receiver: Option<String> = None;
    let mut total = 0usize;
    let mut plain_buf = String::with_capacity(to.len());

    let mut feed_list = |raw_list: &str| {
        if raw_list.is_empty() {
            return;
        }
        plain_text_into(raw_list, &mut plain_buf);
        for name in plain_buf.split([',', ';']).filter(|n| !n.is_empty()) {
            if first_receiver.is_none() {
                first_receiver = Some(String::from(name));
            }
            total += 1;
        }
    };

    feed_list(to);
    for part in query.split('&') {
        let (key, value) = part.split_once('=').unwrap_or((part, ""));
        // Some mail programs attach a file that the address names.
        if key.contains('%')
            || key
                .get(..6)
                .is_some_and(|p| p.eq_ignore_ascii_case("attach"))
        {
            return Err("an address cannot attach a file");
        }
        wrong |= !key.eq_ignore_ascii_case("body") && has_break(value);
        if (key.eq_ignore_ascii_case("to")
            || key.eq_ignore_ascii_case("cc")
            || key.eq_ignore_ascii_case("bcc"))
            && !value.is_empty()
        {
            feed_list(value);
        }
    }
    if wrong {
        return Err("only the text of a mail can have more than one line");
    }
    Ok(match (first_receiver, total) {
        (Some(first), 1) => first,
        (Some(mut first), n) => {
            let _ = write!(first, " and {} more", n - 1);
            first
        }
        _ => String::from("a mail without a receiver"),
    })
}

/// Lets `burst` requests pass at once and then one in each `every_ns`.
#[derive(Clone, Copy, Debug)]
pub struct Limit {
    every_ns: u64,
    burst: u64,
    // The time at which all passed requests are paid.
    paid_at: u64,
}

impl Limit {
    pub const fn new(every_ns: u64, burst: u64) -> Self {
        Self {
            every_ns,
            burst,
            paid_at: 0,
        }
    }

    pub fn allow(&mut self, now_ns: u64) -> bool {
        let from = self.paid_at.max(now_ns);
        if from - now_ns > self.every_ns * (self.burst - 1) {
            return false;
        }
        self.paid_at = from + self.every_ns;
        true
    }
}

const LINK_LIMIT: Limit = Limit::new(1_000_000_000, 3);
/// A program can open a link only this long after a click or a key of the person.
pub const PERSON_NS: u64 = 5_000_000_000;

/// A link can carry data out of a container. Returns `true` when the person must agree first: the
/// sender has no network, its receiver has one and the person did not allow this pair before.
pub fn must_ask(sender_has_network: bool, receiver_has_network: bool, allowed: bool) -> bool {
    !sender_has_network && receiver_has_network && !allowed
}

/// The question about a link does not take an answer in this time.
pub const ANSWER_WAIT_NS: u64 = 1_000_000_000;

/// Protects the question about a link from a click that the person made for something else. The
/// question comes right after a click in a window of the sender. This window can invite the person to
/// click again at the place of the answer.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct AnswerGate {
    shown_ns: Option<u64>,
    open_ns: Option<u64>,
}

impl AnswerGate {
    /// The desktop calls this in each turn after it drew the question. Returns `true` in the turn in
    /// which the answers become free.
    pub fn turn(&mut self, now_ns: u64) -> bool {
        let shown = *self.shown_ns.get_or_insert(now_ns);
        if self.open_ns.is_some() || now_ns.saturating_sub(shown) < ANSWER_WAIT_NS {
            return false;
        }
        self.open_ns = Some(now_ns);
        true
    }

    pub fn is_open(&self) -> bool {
        self.open_ns.is_some()
    }

    /// `pressed_ns` is the time at which the person pressed the button of the pointer. A press from
    /// before counts for nothing, also when its release comes later.
    pub fn takes(&self, pressed_ns: u64) -> bool {
        self.open_ns.is_some_and(|open| pressed_ns >= open)
    }
}

/// Formats the redirect HTML page for `link` into `out`, clearing `out` first with zero heap allocs
/// once `out` has capacity.
pub fn link_page_into(link: &Link, out: &mut String) {
    const HEAD: &str =
        "<!DOCTYPE html><meta charset=\"utf-8\"><meta http-equiv=\"refresh\" content=\"0;url=";
    const MID: &str = "\"><title>Link</title><a href=\"";
    const TAIL: &str = "\">";
    const END: &str = "</a>\n";
    out.clear();
    if !link.address.contains('&') {
        out.reserve(128 + link.address.len() * 3);
        out.push_str(HEAD);
        out.push_str(&link.address);
        out.push_str(MID);
        out.push_str(&link.address);
        out.push_str(TAIL);
        out.push_str(&link.address);
        out.push_str(END);
        return;
    }
    out.reserve(128 + link.address.len() * 3 + 32);
    let push_escaped = |dst: &mut String, mut rest: &str| {
        while let Some(at) = rest.find('&') {
            dst.push_str(&rest[..at]);
            dst.push_str("&amp;");
            rest = &rest[at + 1..];
        }
        dst.push_str(rest);
    };
    out.push_str(HEAD);
    push_escaped(out, &link.address);
    out.push_str(MID);
    push_escaped(out, &link.address);
    out.push_str(TAIL);
    push_escaped(out, &link.address);
    out.push_str(END);
}

/// A page for an image from an older builder. Its browser takes files and no links.
pub fn link_page(link: &Link) -> String {
    let mut out = String::new();
    link_page_into(link, &mut out);
    out
}

/// A link waits while the person uses a menu or a dialog of the desktop. After this time it ends. It
/// would surprise the person.
pub const LINK_WAIT_NS: u64 = 30_000_000_000;
// Links that wait for the desktop at the same time, from all guests.
const MAX_WAITING_LINKS: usize = 4;
// Guests that the desk remembers. More guests cannot run at the same time.
const MAX_SENDERS: usize = 64;
const MAX_ALLOWED: usize = 16;

/// A link of a guest that waits for the desktop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkRequest {
    pub sender: Binding,
    /// The number of the program in a guest with several programs. 0 is the program of the session.
    pub launch_id: u32,
    pub link: Link,
    at_ns: u64,
}

struct Sender {
    id: Binding,
    limit: Limit,
    // The time of the last question about this sender. An older click does not count after it.
    asked_at: Option<u64>,
    allowed: Vec<IntentTarget>,
}

/// Holds the links of all guests and the answers of the person. A new session has a new number, so
/// an answer ends with its session.
pub struct LinkDesk {
    senders: Vec<Sender>,
    waiting: VecDeque<LinkRequest>,
}

impl LinkDesk {
    pub const fn new() -> Self {
        Self {
            senders: Vec::new(),
            waiting: VecDeque::new(),
        }
    }

    fn sender(&mut self, id: Binding) -> &mut Sender {
        let at = self
            .senders
            .iter()
            .position(|s| s.id == id)
            .unwrap_or_else(|| {
                if self.senders.len() >= MAX_SENDERS {
                    self.senders.remove(0);
                }
                self.senders.push(Sender {
                    id,
                    limit: LINK_LIMIT,
                    asked_at: None,
                    allowed: Vec::new(),
                });
                self.senders.len() - 1
            });
        &mut self.senders[at]
    }

    /// Takes a link and returns the answer for the guest. `last_input_ns` is the time of the last
    /// click or key of the person in a window of this guest.
    pub fn receive(
        &mut self,
        id: Binding,
        launch_id: u32,
        address: &str,
        last_input_ns: Option<u64>,
        now_ns: u64,
    ) -> u64 {
        let Ok(link) = Link::parse(address) else {
            return ANSWER_NOT_ALLOWED;
        };
        self.forget_old(now_ns);
        let full = self.waiting.len() >= MAX_WAITING_LINKS;
        let sender = self.sender(id);
        let fresh = last_input_ns.is_some_and(|at| {
            now_ns.saturating_sub(at) <= PERSON_NS && sender.asked_at.is_none_or(|asked| at > asked)
        });
        if !fresh {
            return ANSWER_NOT_ALLOWED;
        }
        if full || !sender.limit.allow(now_ns) {
            return ANSWER_TOO_MANY;
        }
        self.waiting.push_back(LinkRequest {
            sender: id,
            launch_id,
            link,
            at_ns: now_ns,
        });
        ANSWER_TAKEN
    }

    fn forget_old(&mut self, now_ns: u64) {
        self.waiting
            .retain(|request| now_ns.saturating_sub(request.at_ns) < LINK_WAIT_NS);
    }

    pub fn take(&mut self, now_ns: u64) -> Option<LinkRequest> {
        self.forget_old(now_ns);
        self.waiting.pop_front()
    }

    /// The desktop asks the person about a link of this sender. Its other links do not wait behind
    /// the question.
    pub fn asked(&mut self, id: Binding, now_ns: u64) {
        self.waiting.retain(|request| request.sender != id);
        self.sender(id).asked_at = Some(now_ns);
    }

    /// The person lets this sender open links in this program until the session ends.
    pub fn allow(&mut self, id: Binding, target: IntentTarget) {
        let allowed = &mut self.sender(id).allowed;
        if !allowed.contains(&target) && allowed.len() < MAX_ALLOWED {
            allowed.push(target);
        }
    }

    pub fn is_allowed(&self, id: Binding, target: &IntentTarget) -> bool {
        self.senders
            .iter()
            .any(|s| s.id == id && s.allowed.contains(target))
    }
}

impl Default for LinkDesk {
    fn default() -> Self {
        Self::new()
    }
}
