use super::backing::BlkBacking;
use super::device::{Active, BlkDevice};
use super::guest_io::{get, put, put_sparse};
use crate::blk_channel::Request;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::start_record;
use cranos_runtime::virtio_blk::Step;

impl<'a> BlkDevice<'a> {
    pub(super) unsafe fn advance(&mut self, active: &mut Active, mem: &GuestMemTable) -> bool {
        while let Some(step) = active.request.step() {
            let reply = if active.sent {
                None
            } else {
                let request = match step {
                    Step::Identify { len } => {
                        let id = self.id.as_slice_bounded(len);
                        let len = id.len();
                        let ok = unsafe { put(&active.request, [id], mem, None) };
                        active.request.advance(len, ok);
                        continue;
                    }
                    Step::Read { offset, len } => {
                        let began = crate::cpu::now_nanos();
                        if let Some(data) = self.backing.known(offset, len) {
                            let record = self.record.as_deref();
                            let ok = unsafe { put(&active.request, data.slices(), mem, record) };
                            active.request.advance(len, ok);
                            if let Some(record) = record {
                                let now = crate::cpu::now_nanos();
                                record.mark(start_record::Step::Read, || now);
                                record.read(len as u64, now.saturating_sub(began));
                                record
                                    .part(start_record::Part::Direct, || now.saturating_sub(began));
                            }
                            continue;
                        }
                        match &self.backing {
                            BlkBacking::Slice(disk) => {
                                let ok = usize::try_from(offset)
                                    .ok()
                                    .and_then(|start| {
                                        start.checked_add(len).map(|end| (start, end))
                                    })
                                    .and_then(|(start, end)| disk.get(start..end))
                                    .is_some_and(|slice| unsafe {
                                        put(&active.request, [slice], mem, self.record.as_deref())
                                    });
                                active.request.advance(len, ok);
                                continue;
                            }
                            BlkBacking::RamRw(disk) => {
                                let ok = disk.read_slices(offset, len).is_some_and(
                                    |(written, zero_len)| unsafe {
                                        put_sparse(
                                            &active.request,
                                            written,
                                            zero_len,
                                            mem,
                                            self.record.as_deref(),
                                        )
                                    },
                                );
                                active.request.advance(len, ok);
                                continue;
                            }
                            _ => Some(Request::Read(offset, len)),
                        }
                    }
                    Step::Write { offset, len } => {
                        if let BlkBacking::RamRw(disk) = &mut self.backing {
                            let mut total = 0usize;
                            let backed = active.request.memory(len).all(|(addr, part_len)| {
                                total = total.saturating_add(part_len);
                                mem.is_range_backed(addr, part_len)
                            });
                            let ok = backed
                                && total == len
                                && disk.write_from(offset, len, |mut dst| {
                                    for (addr, part_len) in active.request.memory(len) {
                                        let (part, next) =
                                            core::mem::take(&mut dst).split_at_mut(part_len);
                                        dst = next;
                                        if !unsafe { mem.read_bytes(addr, part) } {
                                            return false;
                                        }
                                    }
                                    dst.is_empty()
                                });
                            active.request.advance(len, ok);
                            continue;
                        }
                        let data = unsafe { get(&active.request, len, mem) };
                        data.map(|data| Request::Write(offset, data))
                    }
                    Step::Flush => Some(Request::Flush),
                };
                match (request, self.backing.channel()) {
                    (None, _) => Some(Err(())),
                    (Some(request), None) => Some(self.backing.run(request)),
                    (Some(request), Some(channel)) => {
                        self.pace.start(crate::cpu::now_nanos());
                        channel.submit(request);
                        active.sent = true;
                        None
                    }
                }
            };
            let reply = match (reply, self.backing.channel()) {
                (Some(reply), _) => reply,
                (None, None) => Err(()),
                (None, Some(channel)) => {
                    let waits = matches!(self.backing, BlkBacking::ApProxy { waits: true, .. });
                    let reply = loop {
                        match channel.take_reply() {
                            None if waits => core::hint::spin_loop(),
                            reply => break reply,
                        }
                    };
                    let Some(reply) = reply else {
                        return false;
                    };
                    active.sent = false;
                    reply
                }
            };
            if active.dropped {
                return true;
            }
            let (len, ok) = match (step, reply) {
                (Step::Read { len, .. }, Ok(data)) => {
                    let record = self.record.as_deref();
                    let ok = data.len() == len
                        && unsafe { put(&active.request, data.slices(), mem, record) };
                    (len, ok)
                }
                (Step::Write { len, .. }, reply) => (len, reply.is_ok()),
                (_, reply) => (0, reply.is_ok()),
            };
            active.request.advance(len, ok);
        }
        true
    }
}
