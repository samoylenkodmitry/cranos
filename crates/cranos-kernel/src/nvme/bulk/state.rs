use std::sync::{Arc, OnceLock};

use cranos_runtime::kernel_client_tasks_tray_hotpath::nvme_bulk_select_write_slot;

use super::super::queue::NvmeQueue;
use super::super::{kprintln, mem};

pub(super) type Result<T> = core::result::Result<T, &'static str>;
pub(super) type Reply = Arc<OnceLock<Result<Piece>>>;

pub(in super::super) const QUEUE: u16 = 2;
/// So many commands can be on their way.
pub const PLACES: usize = 16;
pub(super) const PIECE: usize = 512 * 1024;
pub(super) const PAGE: usize = 4096;
/// Idle background share of the second queue when no foreground I/O uses the first queue.
/// Leaves `PLACES - PLACES_LATER` (4) slots immediately free for an urgent start while allowing
/// background snapshot loads (up to 12) and saves (up to `PLACES / 2` = 8) to saturate NVMe.
pub const PLACES_LATER: usize = 12;
pub(super) const OTHERS_NS: u64 = 5_000_000;
const MAX_BREAKS: u8 = 2;

pub(super) struct Buffer {
    pub(super) data: u64,
    pub(super) list: u64,
}

/// Data in the memory of the driver. Nobody changes it: the data of a read, or the data for a write.
pub struct Piece(pub(super) Data);

/// Empty memory of the driver for the data of a write. Any core can fill it.
pub struct Blank(pub(super) Data);

pub(super) enum Data {
    Place(Arc<Buffer>, usize),
    Own(Vec<u8>),
}

impl Blank {
    /// Copies the data. It is not longer than [`super::Stream::piece`].
    pub fn fill(mut self, from: &[u8]) -> Piece {
        match &mut self.0 {
            Data::Place(buffer, len) => {
                assert!(from.len() <= *len);
                // SAFETY: no command and no other core has the buffer before the end of this function.
                unsafe {
                    core::ptr::copy_nonoverlapping(
                        from.as_ptr(),
                        buffer.data as *mut u8,
                        from.len(),
                    )
                };
                *len = from.len();
            }
            Data::Own(data) => {
                data.clear();
                data.extend_from_slice(from);
            }
        }
        Piece(self.0)
    }
}

impl Piece {
    pub fn bytes(&self) -> &[u8] {
        match &self.0 {
            // SAFETY: the drive has ended its command, and the buffer gets no new one before the drop.
            Data::Place(buffer, len) => unsafe {
                core::slice::from_raw_parts(buffer.data as *const u8, *len)
            },
            Data::Own(data) => data,
        }
    }
}

pub(super) struct Command {
    pub(super) cid: u16,
    pub(super) buffer: Arc<Buffer>,
    pub(super) len: usize,
    pub(super) writes: bool,
    pub(super) reply: Option<Reply>,
}

impl Command {
    pub(super) fn is_lost_write(&self) -> bool {
        self.writes
            && self
                .reply
                .as_ref()
                .is_none_or(|reply| Arc::strong_count(reply) == 1)
    }
}

pub(in super::super) struct Bulk {
    pub(in super::super) queue: NvmeQueue,
    pub(in super::super) works: bool,
    buffers: Vec<Arc<Buffer>>,
    pub(super) commands: Vec<Command>,
    pub(super) command_cids: [u16; PLACES],
    pub(super) oldest_since: u64,
    pub(super) breaks: u8,
}

impl Bulk {
    pub(in super::super) fn new(queue: NvmeQueue) -> Self {
        Self {
            queue,
            works: true,
            buffers: Vec::new(),
            commands: Vec::with_capacity(PLACES),
            command_cids: [0; PLACES],
            oldest_since: 0,
            breaks: 0,
        }
    }

    pub(in super::super) fn is_busy(&self) -> bool {
        !self.commands.is_empty()
    }

    pub(in super::super) fn end_all(&mut self, error: &'static str) {
        for reply in self
            .commands
            .iter_mut()
            .filter_map(|command| command.reply.take())
        {
            let _ = reply.set(Err(error));
        }
    }

    pub(in super::super) fn drive_stopped(&mut self) {
        self.end_all("the NVMe controller started again");
        self.commands.clear();
        self.queue.reset();
        if self.works && self.breaks >= MAX_BREAKS {
            kprintln!(
                "[nvme] the second queue gave wrong answers, so the store uses the first one"
            );
            self.works = false;
        }
    }

    fn ensure_buffers(&mut self, piece: usize) {
        if self.buffers.is_empty() {
            self.buffers.reserve(PLACES);
            let buffer =
                || mem::alloc_dma_zeroed(piece + PAGE, PAGE).map(|data| Buffer::new(data, piece));
            self.buffers
                .extend((0..PLACES).map_while(|_| buffer()).map(Arc::new));
            if self.buffers.is_empty() {
                kprintln!("[nvme] no memory for the second queue, so the store uses the first one");
                self.works = false;
            }
        }
    }

    pub(super) fn free_buffer(&mut self, piece: usize) -> Option<Arc<Buffer>> {
        self.ensure_buffers(piece);
        // A command and an answer hold a second reference.
        self.buffers
            .iter_mut()
            .find_map(|buffer| Arc::get_mut(buffer).is_some().then(|| buffer.clone()))
    }

    pub(super) fn free_write_buffer(
        &mut self,
        piece: usize,
        max_used: usize,
    ) -> Option<Arc<Buffer>> {
        self.ensure_buffers(piece);
        let n = self.buffers.len().min(PLACES);
        let mut counts = [0usize; PLACES];
        for (slot, buffer) in counts[..n].iter_mut().zip(self.buffers.iter()) {
            *slot = Arc::strong_count(buffer);
        }
        let idx = nvme_bulk_select_write_slot(&counts[..n], max_used)?;
        self.buffers.get(idx).cloned()
    }
}

impl Buffer {
    fn new(data: u64, len: usize) -> Self {
        let list = data + len as u64;
        for page in 1..len / PAGE {
            // SAFETY: the list has its own page after the data.
            unsafe {
                (list as *mut u64)
                    .add(page - 1)
                    .write_volatile(data + (page * PAGE) as u64)
            };
        }
        Self { data, list }
    }
}
