use cranos_runtime::guest_mem::GuestMemTable;

use super::super::addr::MAX_CONSOLE_BYTES;
use super::super::bus::MmioBus;
use super::super::device::{MAX_QUEUE_SIZE, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, next_request};

impl<'a> MmioBus<'a> {
    pub(super) unsafe fn service_console(
        &mut self,
        qidx: usize,
        mem: &GuestMemTable,
        ensure_ram: &mut impl FnMut(u64, usize) -> bool,
    ) {
        let mut budget = MAX_QUEUE_SIZE;
        while budget > 0 {
            budget -= 1;
            let Some(head) =
                (unsafe { next_request(&mut self.console.queues[qidx], mem, ensure_ram) })
            else {
                break;
            };
            let mut idx = head;
            let mut written = 0u32;
            for _ in 0..MAX_QUEUE_SIZE {
                let Some((addr, len, flags, next)) =
                    (unsafe { self.console.queues[qidx].read_desc(mem, idx) })
                else {
                    break;
                };
                let is_write = (flags & VRING_DESC_F_WRITE) != 0;
                if qidx == 1 && !is_write {
                    let take = (len as usize)
                        .min(MAX_CONSOLE_BYTES.saturating_sub(self.console_out.len()));
                    if take > 0 && mem.layout().gpa_to_offset(addr, take).is_some() {
                        ensure_ram(addr, take);
                        let start = self.console_out.len();
                        self.console_out.resize(start + take, 0);
                        if !unsafe { mem.read_bytes(addr, &mut self.console_out[start..]) } {
                            self.console_out.truncate(start);
                        }
                    }
                } else if qidx == 0 && is_write {
                    let avail = self.console_rx.len().saturating_sub(self.console_rx_pos);
                    let take = (len as usize).min(avail);
                    if take > 0 && mem.layout().gpa_to_offset(addr, take).is_some() {
                        ensure_ram(addr, take);
                        if unsafe {
                            mem.write_bytes(
                                addr,
                                &self.console_rx[self.console_rx_pos..self.console_rx_pos + take],
                            )
                        } {
                            self.console_rx_pos += take;
                            written = written.saturating_add(take as u32);
                        }
                    }
                }
                if (flags & VRING_DESC_F_NEXT) == 0 {
                    break;
                }
                idx = next;
            }
            if unsafe { self.console.queues[qidx].push_used(mem, head, written) } {
                self.console.irq_status |= 1;
            }
        }
    }
}
