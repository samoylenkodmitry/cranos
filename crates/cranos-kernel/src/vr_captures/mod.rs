//! Bare-metal CranVR persistence, capture storage, PNG cutouts/screenshots, zero-reencode MP4
//! recording, and non-ADB Quest capture receiver.
//!
//! - Host Ed25519 identity (`CRANVR.ID`) and paired headset keys (`CRANVR.KEY`) persist across
//!   reboots on the EFI System Partition via `fat32::save`.
//! - Screenshots, polygon cutouts, MP4 recordings, and synced Quest captures go into a bounded
//!   128 MiB RAM store served over `/vr/captures` and `/vr/captures/<name>`. A job of the desktop core
//!   gives each of them to a FAT volume with enough space while the desktop goes on. See [`poll`].

mod client_rx;
mod identity;
mod media;
mod persist;
mod store;

pub use client_rx::{
    BareMetalClientCaptureReceiver, ClientCaptureNotice, receive_quest_sync_capture,
};
pub use identity::{load_or_create_identity, load_paired_keys, save_paired_keys};
pub use media::{
    ActiveMp4Recording, ParameterSets, RecordingTarget, cut_desktop_polygon,
    encode_desktop_screenshot_png, inspect_annex_b,
};
pub use persist::{
    Then, capture_desktop_cutout, capture_desktop_screenshot, capture_sample_mp4_recording, finish,
    is_saving, poll, retry_unsaved, save_capture, take_headset_note,
};
pub use store::{
    active_storage_root, capture_count, discard_unsaved_capture, list_captures_json,
    ram_only_count, read_capture, set_storage_root, storage_root, work_state,
};
