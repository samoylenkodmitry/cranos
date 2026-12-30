//! Non-blocking model file streamer into identity-mapped physical RAM (`#415`).
//!
//! For NVMe ext4/exFAT files, resolves the extent map cooperatively via [`crate::read_later`],
//! pipelines up to [`crate::nvme::PLACES`] concurrent 512 KiB reads on NVMe Queue #2
//! ([`crate::nvme::Stream`]), and offloads memory copies to idle AP cores via [`crate::spare_work`].
//! For SATA/USB or ISO media, steps bounded chunks per desktop pass so the main loop never stalls.

mod copy_pool;
mod fallback;
mod nvme_pipe;
mod streamer;

pub use streamer::DiskModelStreamer;
