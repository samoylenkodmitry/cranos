use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use crate::own_core;

#[derive(Clone)]
pub(in crate::svm_uefi) enum DiskSource {
    File {
        path: String,
        file: crate::ext4::OpenFile,
    },
    Raw {
        disk_idx: usize,
        hw_identity: String,
    },
    Memory {
        name: &'static str,
        bytes: Arc<Vec<u8>>,
        sha256: [u8; 32],
    },
}

pub(super) fn copy_start_bytes(data: &crate::start_reads::Bytes, to: &mut [u8]) {
    let mut pos = 0usize;
    for slice in data.slices() {
        let n = slice.len().min(to.len().saturating_sub(pos));
        to[pos..pos + n].copy_from_slice(&slice[..n]);
        pos += n;
    }
    to[pos..].fill(0);
}

impl DiskSource {
    pub(super) fn read(&mut self, at: u64, to: &mut [u8]) -> bool {
        self.read_with_start(at, to, None)
    }

    pub(super) fn read_with_start(
        &mut self,
        at: u64,
        to: &mut [u8],
        start: Option<&crate::start_reads::StartReads>,
    ) -> bool {
        match self {
            // Only the desktop core uses the drives.
            Self::File { file, .. } => own_core::read_on_desktop(|| {
                if let Some(sr) = start
                    && let crate::start_reads::Answer::Data(data) = sr.read(at, to.len())
                {
                    copy_start_bytes(&data, to);
                    return true;
                }
                read_ext4_range(file, at, to)
            }),
            Self::Raw { disk_idx, .. } => {
                own_core::read_on_desktop(|| crate::nvme::read_bytes(*disk_idx, at, to).is_ok())
            }
            Self::Memory { bytes, .. } => {
                let bytes = bytes.get(at as usize..).unwrap_or_default();
                let len = bytes.len().min(to.len());
                to[..len].copy_from_slice(&bytes[..len]);
                to[len..].fill(0);
                true
            }
        }
    }
}

pub(in crate::svm_uefi) fn read_ext4_range(
    file: &mut crate::ext4::OpenFile,
    byte_off: u64,
    dst: &mut [u8],
) -> bool {
    dst.fill(0);
    let mut got = 0usize;
    while got < dst.len() {
        match file.read_at(byte_off + got as u64, &mut dst[got..]) {
            Ok(0) => break,
            Ok(n) => got += n,
            Err(_) => return false,
        }
    }
    true
}
