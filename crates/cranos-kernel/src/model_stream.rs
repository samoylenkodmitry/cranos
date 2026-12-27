//! Non-blocking model file streamer into identity-mapped physical RAM (`#415`).
//!
//! For NVMe ext4/exFAT files, resolves the extent map cooperatively via [`crate::read_later`],
//! pipelines up to [`crate::nvme::PLACES`] concurrent 512 KiB reads on NVMe Queue #2
//! ([`crate::nvme::Stream`]), and offloads memory copies to idle AP cores via [`crate::spare_work`].
//! For SATA/USB or ISO media, steps bounded chunks per desktop pass so the main loop never stalls.

use alloc::collections::VecDeque;
use alloc::sync::Arc;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};

use cranos_runtime::model_load::{DEFAULT_ZERO_STEP_BYTES, ExtentCursor, StreamStep};

use crate::block;
use crate::cpu;
use crate::ext4::{self, DiscoveredModel, ModelExtentMap};
use crate::nvme::{self, OpenDisk, Piece, Stream, Ticket};
use crate::read_later::{Look, read_later};
use crate::spare_work::{self, Work};

const MAX_INFLIGHT_COPIES: usize = 32;
const FALLBACK_PIECE_BYTES: usize = 256 * 1024;
const SPARE_HELP_NS: u64 = 1_500_000;

struct CopyShared {
    dst_phys: u64,
    copied_bytes: AtomicU64,
    inflight: AtomicUsize,
    cancelled: AtomicBool,
}

struct CopyGuard(Arc<CopyShared>);

impl Drop for CopyGuard {
    fn drop(&mut self) {
        self.0.inflight.fetch_sub(1, Ordering::Release);
    }
}

struct PendingTicket {
    ticket: Ticket,
    skip: usize,
    file_off: u64,
    copy_len: usize,
}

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
    Nvme {
        stream: Stream,
        cursor: ExtentCursor,
        pending_step: Option<StreamStep>,
        tickets: VecDeque<PendingTicket>,
        shared: Arc<CopyShared>,
    },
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
            StreamPhase::Nvme { shared, .. } => shared.copied_bytes.load(Ordering::Acquire),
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
            StreamPhase::Nvme {
                stream,
                cursor,
                pending_step,
                tickets,
                shared,
            } => {
                nvme::background::poll();
                // 1. Reap completed NVMe reads and hand their copies to idle APs via `spare_work`.
                let mut works: Vec<Work> = Vec::new();
                let mut reap_err: Option<&'static str> = None;
                let mut i = 0usize;
                while i < tickets.len() {
                    if let Some(res) = tickets[i].ticket.poll() {
                        let Some(pt) = tickets.swap_remove_back(i) else {
                            break;
                        };
                        match res {
                            Ok(answer) => {
                                if works.is_empty() {
                                    works.reserve(tickets.len().clamp(1, 8));
                                }
                                works.push(make_copy_work(
                                    shared.clone(),
                                    answer,
                                    pt.skip,
                                    pt.file_off,
                                    pt.copy_len,
                                ));
                            }
                            Err(e) => {
                                reap_err = Some(e);
                                break;
                            }
                        }
                    } else {
                        i += 1;
                    }
                }
                if !works.is_empty() {
                    spare_work::give(works);
                }
                if let Some(e) = reap_err {
                    shared.cancelled.store(true, Ordering::Release);
                    tickets.clear();
                    drain_inflight_copies(shared);
                    self.phase = StreamPhase::Finished;
                    return Some(Err(e));
                }

                // 2. Submit new NVMe Queue #2 reads and bounded zero-fills within budget.
                let mut zero_works: Vec<Work> = Vec::new();
                while cpu::now_nanos() < deadline {
                    if shared.inflight.load(Ordering::Acquire) + tickets.len()
                        >= MAX_INFLIGHT_COPIES
                    {
                        break;
                    }
                    let step = match pending_step.take().or_else(|| cursor.next_step()) {
                        Some(s) => s,
                        None => break,
                    };
                    match step {
                        StreamStep::Zero { file_off, len } => {
                            if zero_works.is_empty() {
                                zero_works.reserve(4);
                            }
                            zero_works.push(make_zero_work(shared.clone(), file_off, len));
                            if zero_works.len() >= 4 {
                                break;
                            }
                        }
                        StreamStep::Read {
                            disk_off,
                            read_len,
                            skip,
                            file_off,
                            copy_len,
                        } => match stream.read(disk_off, read_len, true) {
                            Ok(Some(ticket)) => {
                                tickets.push_back(PendingTicket {
                                    ticket,
                                    skip,
                                    file_off,
                                    copy_len,
                                });
                            }
                            Ok(None) => {
                                *pending_step = Some(step);
                                break;
                            }
                            Err(e) => {
                                shared.cancelled.store(true, Ordering::Release);
                                tickets.clear();
                                drain_inflight_copies(shared);
                                self.phase = StreamPhase::Finished;
                                return Some(Err(e));
                            }
                        },
                    }
                }
                if !zero_works.is_empty() {
                    spare_work::give(zero_works);
                }

                // 3. Help only when zero spare APs are free (single-core or busy-AP hosts).
                let help_limit = cpu::now_nanos().saturating_add(SPARE_HELP_NS).min(deadline);
                spare_work::help(help_limit);

                if pending_step.is_none()
                    && cursor.is_finished()
                    && tickets.is_empty()
                    && shared.inflight.load(Ordering::Acquire) == 0
                {
                    self.phase = StreamPhase::Finished;
                    return Some(Ok(()));
                }
                None
            }
            StreamPhase::BlockChunk {
                disk_idx,
                cursor,
                done_bytes,
            } => {
                while cpu::now_nanos() < deadline {
                    let Some(step) = cursor.next_step() else {
                        self.phase = StreamPhase::Finished;
                        return Some(Ok(()));
                    };
                    match step {
                        StreamStep::Zero { file_off, len } => {
                            unsafe {
                                core::ptr::write_bytes(
                                    (self.dst_phys + file_off) as *mut u8,
                                    0,
                                    len,
                                );
                            }
                            *done_bytes = done_bytes.saturating_add(len as u64);
                        }
                        StreamStep::Read {
                            disk_off,
                            skip,
                            file_off,
                            copy_len,
                            ..
                        } => {
                            let res = block::read_bytes_phys(
                                *disk_idx,
                                disk_off + skip as u64,
                                self.dst_phys + file_off,
                                copy_len,
                            );
                            if let Err(e) = res {
                                self.phase = StreamPhase::Finished;
                                return Some(Err(e));
                            }
                            *done_bytes = done_bytes.saturating_add(copy_len as u64);
                        }
                    }
                }
                None
            }
            StreamPhase::IsoChunk { file, offset } => {
                while cpu::now_nanos() < deadline {
                    if *offset >= self.total_bytes {
                        self.phase = StreamPhase::Finished;
                        return Some(Ok(()));
                    }
                    let take =
                        (self.total_bytes - *offset).min(FALLBACK_PIECE_BYTES as u64) as usize;
                    let dst = unsafe {
                        core::slice::from_raw_parts_mut((self.dst_phys + *offset) as *mut u8, take)
                    };
                    match file.read_at(*offset, dst) {
                        Ok(got) if got > 0 => {
                            *offset = offset.saturating_add(got as u64);
                        }
                        Ok(_) => {
                            self.phase = StreamPhase::Finished;
                            return Some(Err("short ISO model read"));
                        }
                        Err(e) => {
                            self.phase = StreamPhase::Finished;
                            return Some(Err(e));
                        }
                    }
                }
                None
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
                let shared = Arc::new(CopyShared {
                    dst_phys: self.dst_phys,
                    copied_bytes: AtomicU64::new(0),
                    inflight: AtomicUsize::new(0),
                    cancelled: AtomicBool::new(false),
                });
                self.phase = StreamPhase::Nvme {
                    stream,
                    cursor,
                    pending_step: None,
                    tickets: VecDeque::with_capacity(16),
                    shared,
                };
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
        if let StreamPhase::Nvme {
            tickets, shared, ..
        } = &mut self.phase
        {
            shared.cancelled.store(true, Ordering::Release);
            tickets.clear();
            drain_inflight_copies(shared);
        }
    }
}

fn make_copy_work(
    shared: Arc<CopyShared>,
    answer: Piece,
    skip: usize,
    file_off: u64,
    copy_len: usize,
) -> Work {
    shared.inflight.fetch_add(1, Ordering::AcqRel);
    let guard = CopyGuard(shared);
    Work::new(move || {
        let _guard = guard;
        if !_guard.0.cancelled.load(Ordering::Acquire) {
            let bytes = answer.bytes();
            let src = &bytes[skip..skip + copy_len];
            // SAFETY: caller guarantees `dst_phys..dst_phys + total_bytes` stays exclusively owned
            // until `inflight` reaches 0; disjoint `ExtentCursor` slices never overlap.
            unsafe {
                core::ptr::copy_nonoverlapping(
                    src.as_ptr(),
                    (_guard.0.dst_phys + file_off) as *mut u8,
                    copy_len,
                );
            }
            _guard
                .0
                .copied_bytes
                .fetch_add(copy_len as u64, Ordering::Release);
        }
        drop(answer);
        None
    })
}

fn make_zero_work(shared: Arc<CopyShared>, file_off: u64, len: usize) -> Work {
    shared.inflight.fetch_add(1, Ordering::AcqRel);
    let guard = CopyGuard(shared);
    Work::new(move || {
        let _guard = guard;
        if !_guard.0.cancelled.load(Ordering::Acquire) {
            // SAFETY: disjoint extent slice exclusively owned until `inflight == 0`.
            unsafe {
                core::ptr::write_bytes((_guard.0.dst_phys + file_off) as *mut u8, 0, len);
            }
            _guard
                .0
                .copied_bytes
                .fetch_add(len as u64, Ordering::Release);
        }
        None
    })
}

fn drain_inflight_copies(shared: &CopyShared) {
    while shared.inflight.load(Ordering::Acquire) > 0 {
        spare_work::help(cpu::now_nanos().saturating_add(250_000));
        core::hint::spin_loop();
    }
}
