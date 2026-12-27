//! Requests that programs in guests send to the desktop. A processor that runs a guest only checks
//! a request and keeps it. The desktop loop takes it and does the work.

use core::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::guest_request::{
    ANSWER_NOT_ALLOWED, ANSWER_UNKNOWN, FIELD_ADDRESS, Frame, KIND_LINK, LinkDesk, LinkRequest,
};
use cranos_runtime::intent::IntentTarget;
use cranos_runtime::notices::{Door, Request};
use cranos_runtime::surface::Binding;

use crate::cpu::now_nanos;
use crate::sync::SpinMutex;

static LINKS: SpinMutex<LinkDesk> = SpinMutex::new(LinkDesk::new());
static LINK_WAITS: AtomicBool = AtomicBool::new(false);
static NOTICES: SpinMutex<Door> = SpinMutex::new(Door::new());
static NOTICE_WAITS: AtomicBool = AtomicBool::new(false);

/// Takes a frame of a guest and returns the answer for it.
pub fn receive(id: Binding, raw: &[u8]) -> u64 {
    match Frame::decode(raw) {
        Ok(frame) if frame.kind == KIND_LINK => receive_link(id, &frame),
        Ok(frame) => {
            let answer = NOTICES.lock().receive(id, &frame, now_nanos());
            NOTICE_WAITS.store(true, Ordering::Release);
            answer
        }
        Err(_) => ANSWER_UNKNOWN,
    }
}

fn receive_link(id: Binding, frame: &Frame) -> u64 {
    let Some(address) = frame.text(FIELD_ADDRESS) else {
        return ANSWER_NOT_ALLOWED;
    };
    let input = crate::live_window::last_person_input(id);
    let launch_id = input.map_or(0, |i| i.launch_id);
    let answer = LINKS
        .lock()
        .receive(id, launch_id, address, input.map(|i| i.at_ns), now_nanos());
    LINK_WAITS.store(true, Ordering::Release);
    answer
}

/// Returns the next link that waits for the desktop. An old one ends here.
pub fn take_link() -> Option<LinkRequest> {
    if !LINK_WAITS.swap(false, Ordering::AcqRel) {
        return None;
    }
    let next = LINKS.lock().take(now_nanos());
    if next.is_some() {
        LINK_WAITS.store(true, Ordering::Release);
    }
    next
}

/// Returns the next request about a message.
pub fn take_notice() -> Option<Request> {
    if !NOTICE_WAITS.swap(false, Ordering::AcqRel) {
        return None;
    }
    let next = NOTICES.lock().take();
    if next.is_some() {
        NOTICE_WAITS.store(true, Ordering::Release);
    }
    next
}

/// The desktop asks the person about a link of this sender now.
pub fn asked(sender: Binding) {
    LINKS.lock().asked(sender, now_nanos());
}

/// The person allows this sender to open links in this program until its session ends.
pub fn allow(sender: Binding, target: IntentTarget) {
    LINKS.lock().allow(sender, target);
}

pub fn is_allowed(sender: Binding, target: &IntentTarget) -> bool {
    LINKS.lock().is_allowed(sender, target)
}
