use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::capture_storage::MAX_SINGLE_CAPTURE_BYTES;
use cranos_runtime::kernel_comp_fb_nvgpu_vr_hotpath::format_capture_limit_err;
use cranos_runtime::kernel_cranpose_clip_search_hotpath::InlineKeyMap;
use cranos_runtime::vr_host_hotpath::ends_with_ascii_ignore_case;
use cranvr_proto::message::{CaptureKind, CaptureOrigin, ClientCaptureEvent};

use crate::cpu;

use super::persist::{Then, save_capture};

const MAX_INFLIGHT_TRANSFERS: usize = 4;

/// Outcome produced by [`BareMetalClientCaptureReceiver::on_event`].
#[derive(Clone, Debug)]
pub enum ClientCaptureNotice {
    State {
        recording: bool,
        capturing: bool,
        finalizing: bool,
    },
    SyncStatus {
        enabled: bool,
        permitted: bool,
        blocked: bool,
    },
    Error {
        kind: CaptureKind,
        message: String,
    },
    // The file is here and goes to the disk. [`take_headset_note`] has the result.
    Received(CaptureKind),
}

struct InFlightTransfer {
    kind: CaptureKind,
    origin: CaptureOrigin,
    prefix: &'static str,
    ext: &'static str,
    content_type: &'static str,
    expected_bytes: usize,
    data: Vec<u8>,
}

/// Receives consent-gated Quest ScreenShare and MediaStore LibrarySync files over TCP into the
/// bounded RAM `CaptureStore`.
#[derive(Default)]
pub struct BareMetalClientCaptureReceiver {
    transfers: InlineKeyMap<u32, InFlightTransfer, MAX_INFLIGHT_TRANSFERS>,
}

impl BareMetalClientCaptureReceiver {
    pub fn clear(&mut self) {
        self.transfers.clear();
    }

    pub fn on_event(&mut self, event: ClientCaptureEvent) -> Option<ClientCaptureNotice> {
        self.on_event_with_then(event, Then::Nothing)
    }

    fn on_event_with_then(
        &mut self,
        event: ClientCaptureEvent,
        override_then: Then,
    ) -> Option<ClientCaptureNotice> {
        match event {
            ClientCaptureEvent::State {
                recording,
                capturing,
                finalizing,
            } => Some(ClientCaptureNotice::State {
                recording,
                capturing,
                finalizing,
            }),
            ClientCaptureEvent::SyncStatus {
                enabled,
                permitted,
                blocked,
            } => Some(ClientCaptureNotice::SyncStatus {
                enabled,
                permitted,
                blocked,
            }),
            ClientCaptureEvent::Error { kind, message, .. } => {
                Some(ClientCaptureNotice::Error { kind, message })
            }
            ClientCaptureEvent::FileStart {
                transfer_id,
                kind,
                origin,
                name,
                total_bytes,
                ..
            } => {
                if self.transfers.len() >= MAX_INFLIGHT_TRANSFERS {
                    return Some(ClientCaptureNotice::Error {
                        kind,
                        message: String::from("Too many concurrent headset capture transfers."),
                    });
                }
                let expected = usize::try_from(total_bytes).unwrap_or(usize::MAX);
                if expected == 0 || expected > MAX_SINGLE_CAPTURE_BYTES {
                    return Some(ClientCaptureNotice::Error {
                        kind,
                        message: format_capture_limit_err(MAX_SINGLE_CAPTURE_BYTES / (1024 * 1024)),
                    });
                }
                let (ext, content_type) = choose_ext_and_mime(kind, &name);
                let prefix = match origin {
                    CaptureOrigin::ScreenShare => "cranvr-headset",
                    CaptureOrigin::LibrarySync => "quest-sync",
                };
                if self
                    .transfers
                    .insert(
                        transfer_id,
                        InFlightTransfer {
                            kind,
                            origin,
                            prefix,
                            ext,
                            content_type,
                            expected_bytes: expected,
                            data: Vec::with_capacity(expected.min(4 * 1024 * 1024)),
                        },
                    )
                    .is_err()
                {
                    return Some(ClientCaptureNotice::Error {
                        kind,
                        message: String::from("Too many concurrent headset capture transfers."),
                    });
                }
                None
            }
            ClientCaptureEvent::FileChunk { transfer_id, data } => {
                let tx = self.transfers.get_mut(&transfer_id)?;
                if tx.data.len().saturating_add(data.len()) > tx.expected_bytes {
                    let kind = tx.kind;
                    self.transfers.remove(&transfer_id);
                    return Some(ClientCaptureNotice::Error {
                        kind,
                        message: String::from("Headset capture transfer exceeded declared size."),
                    });
                }
                tx.data.extend_from_slice(&data);
                None
            }
            ClientCaptureEvent::FileEnd { transfer_id } => {
                let tx = self.transfers.remove(&transfer_id)?;
                if tx.data.len() != tx.expected_bytes {
                    return Some(ClientCaptureNotice::Error {
                        kind: tx.kind,
                        message: String::from("Headset capture transfer ended incomplete."),
                    });
                }
                let kind_str = match tx.kind {
                    CaptureKind::Screenshot => "screenshot",
                    CaptureKind::Video => "video",
                };
                let verb = match tx.origin {
                    CaptureOrigin::ScreenShare => "Saved",
                    CaptureOrigin::LibrarySync => "Synced",
                };
                let then = match override_then {
                    Then::Nothing => Then::Headset(tx.kind, verb),
                    custom => custom,
                };
                match save_capture(tx.prefix, tx.ext, tx.content_type, kind_str, tx.data, then) {
                    Ok(_) => Some(ClientCaptureNotice::Received(tx.kind)),
                    Err(message) => Some(ClientCaptureNotice::Error {
                        kind: tx.kind,
                        message,
                    }),
                }
            }
        }
    }
}

/// Runs a complete consent-gated Quest `LibrarySync` transfer through
/// [`BareMetalClientCaptureReceiver`] (`FileStart` -> `FileChunk` -> `FileEnd`).
pub fn receive_quest_sync_capture(
    kind: CaptureKind,
    hint_name: &str,
    data: Vec<u8>,
    then: Then,
) -> Result<String, String> {
    let mut rx = BareMetalClientCaptureReceiver::default();
    let total_bytes = u64::try_from(data.len()).unwrap_or(u64::MAX);
    if let Some(ClientCaptureNotice::Error { message, .. }) = rx.on_event_with_then(
        ClientCaptureEvent::FileStart {
            transfer_id: 1,
            kind,
            origin: CaptureOrigin::LibrarySync,
            name: String::from(hint_name),
            total_bytes,
            started_at_client_ns: cpu::now_nanos(),
        },
        then,
    ) {
        return Err(message);
    }
    let chunk_size = (data.len() / 2).max(1);
    for chunk in data.chunks(chunk_size) {
        if let Some(ClientCaptureNotice::Error { message, .. }) = rx.on_event_with_then(
            ClientCaptureEvent::FileChunk {
                transfer_id: 1,
                data: chunk.to_vec(),
            },
            then,
        ) {
            return Err(message);
        }
    }
    match rx.on_event_with_then(ClientCaptureEvent::FileEnd { transfer_id: 1 }, then) {
        Some(ClientCaptureNotice::Received(_)) => Ok(String::from(hint_name)),
        Some(ClientCaptureNotice::Error { message, .. }) => Err(message),
        _ => Err(String::from("Headset capture transfer failed.")),
    }
}

fn choose_ext_and_mime(kind: CaptureKind, hint: &str) -> (&'static str, &'static str) {
    match kind {
        CaptureKind::Screenshot => {
            if ends_with_ascii_ignore_case(hint, ".jpg")
                || ends_with_ascii_ignore_case(hint, ".jpeg")
            {
                ("jpg", "image/jpeg")
            } else {
                ("png", "image/png")
            }
        }
        CaptureKind::Video => ("mp4", "video/mp4"),
    }
}
