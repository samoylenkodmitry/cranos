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

use alloc::{collections::VecDeque, format, string::String, vec::Vec};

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

impl Frame {
    pub fn decode(raw: &[u8]) -> Result<Self, &'static str> {
        if !is_frame(raw) || raw.len() < HEADER_BYTES || raw.len() > MAX_FRAME_BYTES {
            return Err("this is no request");
        }
        let u16_at = |at: usize| u16::from_le_bytes([raw[at], raw[at + 1]]);
        let u32_at = |at: usize| u32::from_le_bytes([raw[at], raw[at + 1], raw[at + 2], raw[at + 3]]);
        if u16_at(4) != VERSION {
            return Err("unknown version of a request");
        }
        if u32_at(12) as usize != raw.len() - HEADER_BYTES {
            return Err("the request has another length");
        }
        let mut fields = Vec::new();
        let mut at = HEADER_BYTES;
        while at < raw.len() {
            if raw.len() - at < 4 {
                return Err("a field is cut");
            }
            let (tag, len) = (u16_at(at), u16_at(at + 2) as usize);
            at += 4;
            let bytes = raw.get(at..at + len).ok_or("a field is cut")?;
            if fields.iter().any(|(t, _)| *t == tag) {
                return Err("a field is there twice");
            }
            fields.push((tag, bytes.to_vec()));
            at += len;
        }
        Ok(Self { kind: u16_at(6), number: u32_at(8), fields })
    }

    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = Vec::from(MAGIC);
        out.extend_from_slice(&VERSION.to_le_bytes());
        out.extend_from_slice(&self.kind.to_le_bytes());
        out.extend_from_slice(&self.number.to_le_bytes());
        out.extend_from_slice(&[0; 4]);
        for (tag, bytes) in &self.fields {
            out.extend_from_slice(&tag.to_le_bytes());
            out.extend_from_slice(&u16::try_from(bytes.len()).map_err(|_| "a field is too long")?.to_le_bytes());
            out.extend_from_slice(bytes);
        }
        if out.len() > MAX_FRAME_BYTES {
            return Err("the request is too long");
        }
        let len = (out.len() - HEADER_BYTES) as u32;
        out[12..16].copy_from_slice(&len.to_le_bytes());
        Ok(out)
    }

    pub fn bytes(&self, tag: u16) -> Option<&[u8]> {
        self.fields.iter().find(|(t, _)| *t == tag).map(|(_, bytes)| bytes.as_slice())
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
        ["http://", "https://", "mailto:"].iter().any(|scheme| text.starts_with(scheme))
    }

    pub fn parse(text: &str) -> Result<Self, &'static str> {
        if text.len() > MAX_LINK_BYTES {
            return Err("the address is too long");
        }
        if !text.bytes().all(|b| (0x21..0x7f).contains(&b)) {
            return Err("the address has a character that no address can have");
        }
        let (scheme, rest) = text.split_once(':').ok_or("the address has no scheme")?;
        let scheme = scheme.to_ascii_lowercase();
        let (media, place) = match scheme.as_str() {
            "http" | "https" => {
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
                (MediaType::WebLink, host)
            }
            "mailto" => {
                let (to, query) = rest.split_once('?').unwrap_or((rest, ""));
                // Some mail programs attach a file that the address names.
                let attaches = query.split('&').any(|part| {
                    let key = part.split('=').next().unwrap_or_default();
                    let key = key.to_ascii_lowercase();
                    key.contains('%') || key.starts_with("attach")
                });
                if attaches {
                    return Err("an address cannot attach a file");
                }
                (MediaType::MailLink, to)
            }
            _ => return Err("only web and mail addresses can open in another program"),
        };
        let place = String::from(place);
        let mut address = format!("{scheme}:");
        for c in rest.chars() {
            match c {
                '\'' => address.push_str("%27"),
                '"' => address.push_str("%22"),
                '\\' => address.push_str("%5C"),
                '`' => address.push_str("%60"),
                '<' => address.push_str("%3C"),
                '>' => address.push_str("%3E"),
                c => address.push(c),
            }
        }
        if address.len() > MAX_LINK_BYTES {
            return Err("the address is too long");
        }
        Ok(Self { media, address, place })
    }
}

/// Lets `burst` requests pass at once and then one in each `every_ns`.
#[derive(Clone, Copy, Debug)]
pub struct Limit {
    every_ns: u64,
    burst: u64,
    /// The time at which all passed requests are paid.
    paid_at: u64,
}

impl Limit {
    pub const fn new(every_ns: u64, burst: u64) -> Self {
        Self { every_ns, burst, paid_at: 0 }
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

/// A page for an image from an older builder. Its browser takes files and no links.
pub fn link_page(link: &Link) -> String {
    let address = link.address.replace('&', "&amp;");
    format!(
        "<!DOCTYPE html><meta charset=\"utf-8\"><meta http-equiv=\"refresh\" content=\"0;url={address}\">\
         <title>Link</title><a href=\"{address}\">{address}</a>\n"
    )
}

/// Links that wait for the desktop at the same time, from all guests.
const MAX_WAITING_LINKS: usize = 4;
/// Guests that the desk remembers. More guests cannot run at the same time.
const MAX_SENDERS: usize = 64;
const MAX_ALLOWED: usize = 16;

/// A link of a guest that waits for the desktop.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct LinkRequest {
    pub sender: Binding,
    /// The number of the program in a guest with several programs. 0 is the program of the session.
    pub launch_id: u32,
    pub link: Link,
}

struct Sender {
    id: Binding,
    limit: Limit,
    /// The time of the last question about this sender. An older click does not count after it.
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
        Self { senders: Vec::new(), waiting: VecDeque::new() }
    }

    fn sender(&mut self, id: Binding) -> &mut Sender {
        let at = self.senders.iter().position(|s| s.id == id).unwrap_or_else(|| {
            if self.senders.len() >= MAX_SENDERS {
                self.senders.remove(0);
            }
            self.senders.push(Sender { id, limit: LINK_LIMIT, asked_at: None, allowed: Vec::new() });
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
        self.waiting.push_back(LinkRequest { sender: id, launch_id, link });
        ANSWER_TAKEN
    }

    pub fn take(&mut self) -> Option<LinkRequest> {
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
        self.senders.iter().any(|s| s.id == id && s.allowed.contains(target))
    }
}

impl Default for LinkDesk {
    fn default() -> Self {
        Self::new()
    }
}
