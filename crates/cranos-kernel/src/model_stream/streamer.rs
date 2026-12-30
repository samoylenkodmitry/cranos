use cranos_runtime::model_load::{DEFAULT_ZERO_STEP_BYTES, ExtentCursor};

use crate::block;
use crate::cpu;
use crate::ext4::{self, DiscoveredModel, ModelExtentMap};
use crate::nvme::{self, OpenDisk, Stream};
use crate::read_later::{Look, read_later};

use super::copy_pool::FALLBACK_PIECE_BYTES;
use super::fallback::{poll_block_chunk, poll_iso_chunk};
use super::nvme_pipe::NvmePipeline;

/// Incremental, cancellable streamer that fills `dst_phys..dst_phys + model.size_bytes`.
///
/// Dropping this streamer guarantees zero in-flight `spare_work` copies still touch `dst_phys`,
/// so the caller may immediately release or deallocate the destination buffer after drop.
pub struct DiskModelStreamer {
    model: DiscoveredModel,
    dst_phys: u64,
    total_bytes: u64,
    phase: StreamPhase,
}

enum StreamPhase {
    ResolvingExtents(Look<Result<Option<ModelExtentMap>, &'static str>>),
    Nvme(NvmePipeline),
    BlockChunk {
        disk_idx: usize,
        cursor: ExtentCursor,
        done_bytes: u64,
    },
    IsoChunk {
        file: crate::iso9660::IsoFile,
        offset: u64,
    },
    Finished,
}

impl DiskModelStreamer {
    /// Begins streaming `model` into identity-mapped physical RAM at `dst_phys`.
    ///
    /// # Safety
    /// `dst_phys..dst_phys + model.size_bytes` must remain exclusively writable until this
    /// streamer finishes or is dropped.
    pub unsafe fn start(model: DiscoveredModel, dst_phys: u64) -> Self {
        let total_bytes = model.size_bytes;
        let model_for_look = model.clone();
        let mut look = Look::new();
        look.start(async move {
            read_later(move || ext4::collect_model_extents(&model_for_look)).await
        });
        Self {
            model,
            dst_phys,
            total_bytes,
            phase: StreamPhase::ResolvingExtents(look),
        }
    }

    #[inline]
    pub fn total_bytes(&self) -> u64 {
        self.total_bytes
    }

    /// Approximate bytes already materialized in `dst_phys`.
    pub fn done_bytes(&self) -> u64 {
        match &self.phase {
            StreamPhase::ResolvingExtents(_) => 0,
            StreamPhase::Nvme(pipe) => pipe.copied_bytes(),
            StreamPhase::BlockChunk { done_bytes, .. } => *done_bytes,
            StreamPhase::IsoChunk { offset, .. } => *offset,
            StreamPhase::Finished => self.total_bytes,
        }
    }

    /// Highest monotonic byte prefix `[0, N)` completely written to `dst_phys` with release
    /// ordering, safe for concurrent read-only consumers (header probing and GPU DMA).
    pub fn contiguous_ready_bytes(&self) -> u64 {
        match &self.phase {
            StreamPhase::ResolvingExtents(_) => 0,
            StreamPhase::Nvme(pipe) => pipe.contiguous_ready_bytes(),
            StreamPhase::BlockChunk { done_bytes, .. } => *done_bytes,
            StreamPhase::IsoChunk { offset, .. } => *offset,
            StreamPhase::Finished => self.total_bytes,
        }
    }

    /// Advances disk streaming within `budget_ns` on Core 0.
    /// Returns `None` while still streaming, or `Some(Ok(()))` / `Some(Err(msg))` when done.
    pub fn poll(&mut self, budget_ns: u64) -> Option<Result<(), &'static str>> {
        let deadline = cpu::now_nanos().saturating_add(budget_ns.max(500_000));
        match &mut self.phase {
            StreamPhase::Finished => Some(Ok(())),
            StreamPhase::ResolvingExtents(look) => {
                let res = look.poll()?;
                match res {
                    Err(e) => {
                        self.phase = StreamPhase::Finished;
                        Some(Err(e))
                    }
                    Ok(Some(map)) => match self.enter_extent_stream(map) {
                        Ok(()) => None,
                        Err(e) => {
                            self.phase = StreamPhase::Finished;
                            Some(Err(e))
                        }
                    },
                    Ok(None) => {
                        let full = self.model.display_path();
                        match crate::iso9660::open_file(&full) {
                            Ok(file) if file.size() == self.total_bytes => {
                                self.phase = StreamPhase::IsoChunk { file, offset: 0 };
                                None
                            }
                            Ok(_) => {
                                self.phase = StreamPhase::Finished;
                                Some(Err("ISO model file size changed"))
                            }
                            Err(e) => {
                                self.phase = StreamPhase::Finished;
                                Some(Err(e))
                            }
                        }
                    }
                }
            }
            StreamPhase::Nvme(pipe) => {
                let res = pipe.poll(deadline)?;
                self.phase = StreamPhase::Finished;
                Some(res)
            }
            StreamPhase::BlockChunk {
                disk_idx,
                cursor,
                done_bytes,
            } => {
                let res = poll_block_chunk(*disk_idx, cursor, done_bytes, self.dst_phys, deadline)?;
                self.phase = StreamPhase::Finished;
                Some(res)
            }
            StreamPhase::IsoChunk { file, offset } => {
                let res = poll_iso_chunk(file, offset, self.total_bytes, self.dst_phys, deadline)?;
                self.phase = StreamPhase::Finished;
                Some(res)
            }
        }
    }

    fn enter_extent_stream(&mut self, map: ModelExtentMap) -> Result<(), &'static str> {
        let info = block::disk_info(map.disk_idx).ok_or("model block disk disappeared")?;
        let sector = info.sector_size.max(512);
        let disk_bytes = info.total_sectors.saturating_mul(sector as u64);

        if map.disk_idx < nvme::disk_count()
            && let Ok(disk) = OpenDisk::new(map.disk_idx)
        {
            let stream = Stream::new(disk);
            if let Ok(piece) = stream.piece()
                && piece >= sector
            {
                let cursor = ExtentCursor::new(
                    map.extents,
                    map.total_bytes,
                    disk_bytes,
                    sector,
                    piece,
                    DEFAULT_ZERO_STEP_BYTES,
                )
                .ok_or("invalid model extent map")?;
                self.phase = StreamPhase::Nvme(NvmePipeline::new(stream, cursor, self.dst_phys));
                return Ok(());
            }
        }

        let cursor = ExtentCursor::new(
            map.extents,
            map.total_bytes,
            disk_bytes,
            sector,
            FALLBACK_PIECE_BYTES,
            DEFAULT_ZERO_STEP_BYTES,
        )
        .ok_or("invalid model extent map")?;
        self.phase = StreamPhase::BlockChunk {
            disk_idx: map.disk_idx,
            cursor,
            done_bytes: 0,
        };
        Ok(())
    }
}

impl Drop for DiskModelStreamer {
    fn drop(&mut self) {
        if let StreamPhase::Nvme(pipe) = &mut self.phase {
            pipe.cancel_and_drain();
        }
    }
}
