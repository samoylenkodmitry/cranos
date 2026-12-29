//! Bare-metal CranOS backends for Cranpose's unified cross-platform services:
//! non-blocking TCP/UDP/DNS sockets, wall-clock & monotonic time, CSPRNG entropy,
//! durable LFN-backed FAT32 blob storage, local-only push notifications, and
//! Intel HDA / VR headset microphone capture.

mod audio_input;
mod blob_store;
mod services;
mod sockets;

pub use audio_input::poll_audio_input;
pub use services::install;
