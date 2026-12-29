//! Sparse in-memory read-write block disk for Linux `CRWS0001` workspace exchanges.
//!
//! Reports full logical byte capacity (for example `8 MiB`..`72 MiB`) to `virtio-blk` while
//! allocating and zeroing only the prefix actually populated by host inputs or guest writes.
//! Reads beyond the written prefix return zeroes without allocating.

#![forbid(unsafe_code)]

use alloc::vec;
use alloc::vec::Vec;

use crate::builder::{WORKSPACE_MAX_FILE_BYTES, WORKSPACE_MAX_FILES, pack_workspace_into};

/// Sparse in-memory block backing that grows on demand up to a fixed logical capacity.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct SparseRamDisk {
    capacity: usize,
    data: Vec<u8>,
}

impl SparseRamDisk {
    /// Creates an all-zero sparse disk reporting `capacity` bytes with zero heap allocation.
    pub const fn new(capacity: usize) -> Self {
        Self {
            capacity,
            data: Vec::new(),
        }
    }

    /// Logical disk capacity in bytes as reported to the guest block driver.
    #[inline]
    pub const fn capacity(&self) -> usize {
        self.capacity
    }

    /// Logical disk capacity in bytes as `u64`.
    #[inline]
    pub const fn byte_len(&self) -> u64 {
        self.capacity as u64
    }

    /// Currently materialized prefix length in bytes.
    #[inline]
    pub fn allocated_bytes(&self) -> usize {
        self.data.len()
    }

    /// Contiguous prefix bytes written so far (always covers any `CRWS0001` archive at offset `0`).
    #[inline]
    pub fn as_written_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Packs `files` as a `CRWS0001` archive at offset `0`, allocating only the exact archive size.
    pub fn pack_workspace(&mut self, files: &[(&str, &[u8])]) -> Result<usize, &'static str> {
        if self.capacity < 12 {
            return Err("workspace disk too small");
        }
        if files.len() > WORKSPACE_MAX_FILES {
            return Err("workspace exceeds maximum input file limit");
        }
        let mut total = 12usize;
        for &(rel, data) in files {
            if data.len() > WORKSPACE_MAX_FILE_BYTES {
                return Err("workspace entry exceeds maximum file size");
            }
            let need = 8usize
                .checked_add(rel.len())
                .and_then(|n| n.checked_add(data.len()))
                .ok_or("workspace size overflow")?;
            total = total.checked_add(need).ok_or("workspace size overflow")?;
            if total > self.capacity {
                return Err("workspace exceeds disk capacity");
            }
        }
        self.data.clear();
        self.data.resize(total, 0);
        pack_workspace_into(files, &mut self.data)
    }

    /// Copies `dst.len()` bytes starting at `offset` into `dst`, zero-filling beyond the written
    /// prefix. Returns `false` when `[offset, offset + dst.len())` exceeds logical capacity.
    pub fn read_into(&self, offset: u64, dst: &mut [u8]) -> bool {
        let Ok(start) = usize::try_from(offset) else {
            return false;
        };
        let Some(end) = start.checked_add(dst.len()) else {
            return false;
        };
        if end > self.capacity {
            return false;
        }
        let present = self.data.len().saturating_sub(start).min(dst.len());
        if present > 0 {
            dst[..present].copy_from_slice(&self.data[start..start + present]);
        }
        if present < dst.len() {
            dst[present..].fill(0);
        }
        true
    }

    /// Returns the populated slice and trailing implicit zero byte count covering `[offset, offset + len)`
    /// without allocating, or `None` when the range exceeds logical capacity.
    pub fn read_slices(&self, offset: u64, len: usize) -> Option<(&[u8], usize)> {
        let start = usize::try_from(offset).ok()?;
        let end = start.checked_add(len)?;
        if end > self.capacity {
            return None;
        }
        let present = self.data.len().saturating_sub(start).min(len);
        let written = if present > 0 {
            &self.data[start..start + present]
        } else {
            &[]
        };
        Some((written, len - present))
    }

    /// Reads `len` bytes starting at `offset` into a freshly allocated `Vec<u8>`.
    pub fn read_vec(&self, offset: u64, len: usize) -> Option<Vec<u8>> {
        let (written, _) = self.read_slices(offset, len)?;
        let mut out = vec![0u8; len];
        if !written.is_empty() {
            out[..written.len()].copy_from_slice(written);
        }
        Some(out)
    }

    /// Writes `len` bytes at `offset` by letting `fill` populate the destination slice directly
    /// without an intermediate allocation.
    pub fn write_from(
        &mut self,
        offset: u64,
        len: usize,
        fill: impl FnOnce(&mut [u8]) -> bool,
    ) -> bool {
        let Ok(start) = usize::try_from(offset) else {
            return false;
        };
        let Some(end) = start.checked_add(len) else {
            return false;
        };
        if end > self.capacity {
            return false;
        }
        if len == 0 {
            return fill(&mut []);
        }
        let prev_len = self.data.len();
        if end > prev_len {
            self.data.resize(end, 0);
        }
        if !fill(&mut self.data[start..end]) {
            self.data.truncate(prev_len);
            return false;
        }
        true
    }

    /// Writes `src` at `offset`, extending the backing prefix on demand up to `capacity`.
    pub fn write(&mut self, offset: u64, src: &[u8]) -> bool {
        self.write_from(offset, src.len(), |dst| {
            dst.copy_from_slice(src);
            true
        })
    }
}
