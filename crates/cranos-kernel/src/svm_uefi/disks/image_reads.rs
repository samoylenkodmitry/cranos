use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::kernel_svm_uefi_mmio_pass2_hotpath::recycle_piece_buf;
use cranos_runtime::read_blocks::ReadBlocks;

use super::source::{DiskSource, copy_start_bytes};
use crate::cpu;
use crate::sync::SpinMutex;

#[derive(Default)]
pub(super) struct ImageReads {
    pub(super) blocks: Arc<SpinMutex<ReadBlocks>>,
    pub(super) bytes: u64,
    pub(super) again: u64,
    pub(super) reader: Option<DiskSource>,
    pub(super) away: bool,
    pub(super) wanted: Option<(u64, usize)>,
    pub(super) here: Vec<Piece>,
    pub(super) free_bufs: Vec<Vec<u8>>,
    pub(super) missing: bool,
    pub(super) start: Option<Arc<crate::start_reads::StartReads>>,
    pub(super) prefetched: Vec<(u64, u64)>,
}

pub(in crate::svm_uefi) struct Piece {
    pub(super) at: u64,
    pub(in crate::svm_uefi) bytes: Vec<u8>,
    pub(super) good: bool,
    pub(super) used: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
pub(in crate::svm_uefi) enum Blocks {
    Now,
    Later,
}

pub(in crate::svm_uefi) struct Fetch {
    pub(super) disk: usize,
    pub(super) source: DiskSource,
    pub(super) start: Option<Arc<crate::start_reads::StartReads>>,
    pub(in crate::svm_uefi) piece: Piece,
    pub(in crate::svm_uefi) took_ns: u64,
}

impl Fetch {
    pub(in crate::svm_uefi) fn read(&mut self) {
        let since = cpu::now_nanos();
        self.piece.good = self.source.read_with_start(
            self.piece.at,
            &mut self.piece.bytes,
            self.start.as_deref(),
        );
        self.took_ns = cpu::now_nanos().saturating_sub(since);
    }
}

impl ImageReads {
    pub(super) fn read(
        &mut self,
        source: &mut DiskSource,
        at: u64,
        to: &mut [u8],
        blocks: Blocks,
    ) -> bool {
        if matches!(source, DiskSource::Memory { .. }) {
            return source.read(at, to);
        }
        let end = at + to.len() as u64;
        if let Some(piece) = self
            .here
            .iter_mut()
            .find(|piece| piece.at <= at && end <= piece.at + piece.bytes.len() as u64)
        {
            piece.used = true;
            to.copy_from_slice(&piece.bytes[(at - piece.at) as usize..][..to.len()]);
            return piece.good;
        }
        if let Some(start) = &self.start {
            let t0 = cpu::now_nanos();
            if let Some(data) = start.look(at, to.len()) {
                copy_start_bytes(&data, to);
                let took = cpu::now_nanos().saturating_sub(t0);
                self.bytes += to.len() as u64;
                self.again += self.blocks.lock().note(at, to.len());
                self.prefetched.push((to.len() as u64, took));
                return true;
            }
        }
        if blocks == Blocks::Later {
            self.missing = true;
            if !self.away {
                self.wanted.get_or_insert((at, to.len()));
            }
            return false;
        }
        self.count(at, to.len());
        source.read(at, to)
    }

    pub(super) fn count(&mut self, at: u64, bytes: usize) {
        self.bytes += bytes as u64;
        self.again += self.blocks.lock().note(at, bytes);
        if let Some(start) = &self.start {
            start.note(at, bytes);
        }
    }

    pub(super) fn command_ended(&mut self) {
        let waits = self.missing;
        let mut idx = 0;
        while idx < self.here.len() {
            if core::mem::take(&mut self.here[idx].used) && !waits {
                let piece = self.here.swap_remove(idx);
                recycle_piece_buf(&mut self.free_bufs, piece.bytes, 8, 512 * 1024);
            } else {
                idx += 1;
            }
        }
    }
}
