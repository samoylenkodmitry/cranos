use alloc::collections::VecDeque;
use alloc::string::String;
use alloc::vec::Vec;
use std::sync::Mutex;

use cranos_runtime::capture_storage::SavedCaptureNote;
use cranos_runtime::vr_host_hotpath::{write_capture_answer_json, write_capture_retry_all_json};
use cranvr_proto::message::CaptureKind;

use crate::net::HttpClient;

use super::super::store::{active_storage_root, lock};

type SavedCapture = SavedCaptureNote;
type AnswerAllEntry = ((usize, u64), (usize, usize));

/// What happens when the disk has a capture or refuses it.
#[derive(Clone, Copy, Debug)]
pub enum Then {
    /// The desktop shows a message that begins with this text.
    Toast(&'static str),
    /// The headset shows it, see [`take_headset_note`].
    Headset(CaptureKind, &'static str),
    /// The answer to a remote request that asked for this picture (`verb` is `"Saved"` or `"Synced"`).
    Answer(HttpClient, &'static str),
    /// The answer to a remote request that tries all captures in the memory again.
    AnswerAll(HttpClient),
    Nothing,
}

static HEADSET_NOTES: Mutex<VecDeque<(CaptureKind, String)>> = Mutex::new(VecDeque::new());

// Per-client results of remote requests in [`Then::AnswerAll`]: `(persisted, failed)`.
static TRIED: Mutex<Vec<AnswerAllEntry>> = Mutex::new(Vec::new());

pub(super) fn tell(saved: SavedCapture, then: Then, last_try: bool) {
    match then {
        Then::Toast(verb) => crate::cranpose_services_host::show_toast(saved.user_note(verb)),
        Then::Headset(kind, verb) => lock(&HEADSET_NOTES).push_back((kind, saved.user_note(verb))),
        Then::Answer(client, verb) => {
            let mut body = String::with_capacity(256 + saved.name.len() * 2);
            write_capture_answer_json(&mut body, &saved, verb);
            client.answer(&body);
        }
        Then::AnswerAll(client) => {
            let key = (client.conn_idx, client.token);
            let counts = {
                let mut tried = lock(&TRIED);
                let pos = match tried.iter().position(|&(k, _)| k == key) {
                    Some(i) => i,
                    None => {
                        tried.push((key, (0, 0)));
                        tried.len() - 1
                    }
                };
                if saved.persisted_path.is_some() {
                    tried[pos].1.0 += 1;
                } else {
                    tried[pos].1.1 += 1;
                }
                if last_try {
                    tried.swap_remove(pos).1
                } else {
                    return;
                }
            };
            answer_all(client, counts);
        }
        Then::Nothing => {}
    }
}

pub(super) fn answer_all(client: HttpClient, (persisted, failed): (usize, usize)) {
    let root = active_storage_root();
    let mut body = String::with_capacity(128 + root.as_deref().map_or(0, str::len));
    write_capture_retry_all_json(&mut body, persisted, failed, root.as_deref());
    client.answer(&body);
}

/// The next result for the headset.
pub fn take_headset_note() -> Option<(CaptureKind, String)> {
    lock(&HEADSET_NOTES).pop_front()
}
