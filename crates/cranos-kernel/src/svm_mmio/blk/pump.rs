use super::super::device::{VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, ensure_used_ring};
use super::device::{Active, BlkDevice, Counters, QUEUE_SIZE, SEG_MAX};
use crate::blk_channel::ApBlkChannel;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::InlineBlkDescChain;
use cranos_runtime::virtio_blk::{self, Descriptor, Disk, Header};

impl<'a> BlkDevice<'a> {
    /// Takes the replies of the desktop core and starts the next requests. Without `start` the
    /// other requests stay in the queue.
    pub unsafe fn pump(
        &mut self,
        start: bool,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize) -> bool,
        counters: &mut Counters,
    ) {
        for _ in 0..QUEUE_SIZE {
            let mut active = match self.active.take() {
                Some(active) => active,
                None if !start || !self.unread => return,
                None => match unsafe { self.next(mem) } {
                    Some(request) if !self.has_place(&request, ensure_ram) => {
                        self.dev.queues[0].give_back();
                        return;
                    }
                    Some(request) => Active {
                        request,
                        sent: false,
                        dropped: false,
                    },
                    None => {
                        self.unread = false;
                        return;
                    }
                },
            };
            if !unsafe { self.advance(&mut active, mem) } {
                self.active = Some(active);
                return;
            }
            self.pace
                .end(self.backing.channel().map_or(0, ApBlkChannel::replied));
            if !active.dropped {
                unsafe { self.finish(&active.request, mem, counters) };
            }
        }
    }

    // Gives the guest own memory for the data of a request and for the answer to it. A request that runs cannot go
    // back into the queue, so this comes first.
    fn has_place(
        &self,
        request: &virtio_blk::Request,
        ensure_ram: &mut impl FnMut(u64, usize) -> bool,
    ) -> bool {
        let record = self
            .record
            .as_ref()
            .filter(|record| request.is_read() && !record.is_over());
        let clock = || record.map_or(0, |_| crate::cpu::now_nanos());
        let began = clock();
        let has_place = request
            .memory(request.size())
            .chain(request.status().map(|(addr, _)| (addr, 1)))
            .all(|(addr, len)| ensure_ram(addr, len))
            && ensure_used_ring(&self.dev.queues[0], ensure_ram);
        if let Some(record) = record {
            record.copied(clock().saturating_sub(began), 0);
        }
        has_place
    }

    unsafe fn next(&mut self, mem: &GuestMemTable) -> Option<virtio_blk::Request> {
        let queue = &mut self.dev.queues[0];
        let head = unsafe { queue.pop_avail(mem) }?;
        let mut chain = InlineBlkDescChain::new();
        let mut index = head;
        while chain.len() < QUEUE_SIZE as usize {
            let Some((addr, len, flags, next)) = (unsafe { queue.read_desc(mem, index) }) else {
                break;
            };
            chain.push(Descriptor {
                addr,
                len,
                writable: flags & VRING_DESC_F_WRITE != 0,
            });
            if flags & VRING_DESC_F_NEXT == 0 {
                break;
            }
            index = next;
        }
        let disk = Disk {
            len: self.backing.len(),
            writable: self.backing.is_writable(),
        };
        let header = |addr: u64| unsafe {
            Some(Header {
                kind: mem.read_u32(addr)?,
                sector: mem.read_u64(addr.checked_add(8)?)?,
            })
        };
        let exists = |addr, len| mem.layout().gpa_to_offset(addr, len).is_some();
        Some(virtio_blk::Request::new(
            head,
            chain.as_slice(),
            disk,
            header,
            exists,
        ))
    }

    unsafe fn finish(
        &mut self,
        request: &virtio_blk::Request,
        mem: &GuestMemTable,
        counters: &mut Counters,
    ) {
        let mut written = 0;
        if let Some((addr, status)) = request.status() {
            let counter = match status {
                virtio_blk::OK if request.is_read() => Some(&mut counters.reads),
                virtio_blk::OK if request.is_write() => Some(&mut counters.writes),
                virtio_blk::UNSUPPORTED => Some(&mut counters.rejected),
                _ => None,
            };
            if let Some(counter) = counter {
                *counter = counter.saturating_add(1);
            }
            if request.is_read()
                && let Some(record) = &self.record
            {
                let pieces = request.pieces();
                record.answered_read(
                    request.size() as u64,
                    pieces as u64,
                    pieces >= SEG_MAX as usize,
                );
            }
            if mem.layout().gpa_to_offset(addr, 1).is_some() {
                let _ = unsafe { mem.write_u8(addr, status) };
            }
            written = request.written();
        }
        let queue = &mut self.dev.queues[0];
        if unsafe { queue.push_used(mem, request.head, written) } {
            self.dev.irq_status |= 1;
        }
    }
}
