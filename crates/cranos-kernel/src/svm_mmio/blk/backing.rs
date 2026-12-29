use alloc::sync::Arc;

use super::super::GuestDiskFile;
use crate::blk_channel::{ApBlkChannel, Reply, Request};
use crate::builder_volumes::BuilderScratchDisk;
use crate::guest_volume::Volume;
use crate::start_reads::{Bytes, StartReads};
use cranos_runtime::sparse_ram_disk::SparseRamDisk;

/// Backing storage attached to a guest `virtio-blk` MMIO device.
pub enum BlkBacking<'a> {
    Slice(&'a [u8]),
    RamRw(&'a mut SparseRamDisk),
    File(GuestDiskFile),
    Volume(Volume),
    BuilderCache(BuilderScratchDisk),
    ApProxy {
        len: u64,
        channel: &'a ApBlkChannel,
        /// Data that is in the memory already. The core of the guest takes it without the desktop core.
        start: Option<Arc<StartReads>>,
        /// The guest CPU waits for each reply. A guest with one CPU has no loop that takes a reply.
        waits: bool,
    },
    ApVolumeProxy {
        len: u64,
        channel: &'a ApBlkChannel,
    },
    StoragePartProxy {
        channel: &'a ApBlkChannel,
        len: u64,
        rw: bool,
    },
}

impl<'a> BlkBacking<'a> {
    /// Total byte capacity of the disk image.
    pub fn len(&self) -> u64 {
        match self {
            Self::Slice(s) => s.len() as u64,
            Self::RamRw(s) => s.byte_len(),
            Self::File(f) => f.size(),
            Self::Volume(v) => v.len,
            Self::BuilderCache(d) => d.byte_len(),
            Self::ApProxy { len, .. }
            | Self::ApVolumeProxy { len, .. }
            | Self::StoragePartProxy { len, .. } => *len,
        }
    }

    pub(in super::super) fn is_writable(&self) -> bool {
        matches!(
            self,
            Self::RamRw(_)
                | Self::Volume(_)
                | Self::BuilderCache(_)
                | Self::ApVolumeProxy { .. }
                | Self::StoragePartProxy { rw: true, .. }
        )
    }

    pub(in super::super) fn failed(&self) -> bool {
        match self {
            Self::Volume(volume) => volume.failed(),
            Self::BuilderCache(disk) => disk.failed(),
            Self::ApVolumeProxy { channel, .. } => channel.failed(),
            _ => false,
        }
    }

    pub(super) fn channel(&self) -> Option<&'a ApBlkChannel> {
        match self {
            Self::ApProxy { channel, .. }
            | Self::ApVolumeProxy { channel, .. }
            | Self::StoragePartProxy { channel, .. } => Some(channel),
            _ => None,
        }
    }

    pub(super) fn known(&self, offset: u64, len: usize) -> Option<Bytes> {
        match self {
            Self::ApProxy {
                start: Some(start), ..
            } => start.look(offset, len),
            _ => None,
        }
    }

    pub(super) fn run(&mut self, request: Request) -> Reply {
        let read = |offset: u64, len: usize, get: &mut dyn FnMut(u64, &mut [u8]) -> usize| {
            let mut data = alloc::vec![0; len];
            let mut done = 0;
            while done < len {
                match get(offset + done as u64, &mut data[done..]) {
                    0 => return Err(()),
                    n => done += n,
                }
            }
            Ok(data.into())
        };
        let ok = match (self, request) {
            (Self::Slice(disk), Request::Read(offset, len)) => {
                return Ok(disk[offset as usize..][..len].to_vec().into());
            }
            (Self::RamRw(disk), Request::Read(offset, len)) => {
                return disk.read_vec(offset, len).map(Into::into).ok_or(());
            }
            (Self::RamRw(disk), Request::Write(offset, data)) => disk.write(offset, &data),
            (Self::File(file), Request::Read(offset, len)) => {
                return read(offset, len, &mut |at, dst| {
                    file.read_at(at, dst).unwrap_or(0)
                });
            }
            (Self::Volume(volume), Request::Read(offset, len)) => {
                return read(offset, len, &mut |at, dst| {
                    if volume.read(at, dst) { dst.len() } else { 0 }
                });
            }
            (Self::Volume(volume), Request::Write(offset, data)) => volume.write(offset, &data),
            (Self::Volume(volume), Request::Flush) => volume.flush(),
            (Self::BuilderCache(disk), Request::Read(offset, len)) => {
                return read(offset, len, &mut |at, dst| {
                    if disk.read(at, dst) { dst.len() } else { 0 }
                });
            }
            (Self::BuilderCache(disk), Request::Write(offset, data)) => disk.write(offset, &data),
            (Self::BuilderCache(disk), Request::Flush) => disk.flush(),
            (_, Request::Flush) => true,
            _ => false,
        };
        ok.then(Bytes::new).ok_or(())
    }
}
