use alloc::string::String;

use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::start_record::Request;
use cranos_runtime::venus_bridge::MAX_PENDING_PER_CLIENT;

use super::chain::read_venus_chain;
use super::device::{PendingResponse, VenusDevice};

impl VenusDevice {
    pub(in super::super) unsafe fn write32(
        &mut self,
        off: u32,
        val: u32,
        mem: &GuestMemTable,
        mut submit: impl FnMut(ClientGrant, u16, &[u8], usize) -> Result<(), String>,
    ) {
        if off == 0x0AC {
            self.shm_sel = val;
            return;
        }
        if off == 0x070 && val == 0 {
            self.shm_sel = 0;
            self.pending.clear();
            if let Some(start) = &self.start {
                start.card_worked(0);
            }
        }
        let Some(qidx) = self.dev.write32(off, val) else {
            return;
        };
        if (self.dev.status & 4) == 0 {
            return;
        }
        if qidx == 1 {
            // Cursor queue: acknowledge immediately without action on headless Venus render node.
            for _ in 0..self.dev.queues[1].num {
                let Some(head) = (unsafe { self.dev.queues[1].pop_avail(mem) }) else {
                    break;
                };
                if unsafe { self.dev.queues[1].push_used(mem, head, 0) } {
                    self.dev.irq_status |= 1;
                }
            }
            return;
        }
        if qidx != 0 {
            return;
        }
        for _ in 0..self.dev.queues[0].num {
            if self.pending.len() >= MAX_PENDING_PER_CLIENT {
                break;
            }
            let Some(head) = (unsafe { self.dev.queues[0].pop_avail(mem) }) else {
                break;
            };
            let Some((resp_descs, resp_cap)) = (unsafe {
                read_venus_chain(&self.dev.queues[0], head, mem, &mut self.req_scratch)
            }) else {
                crate::kprintln!("[venus-gpu] rejected descriptor chain head={head}");
                if unsafe { self.dev.queues[0].push_used(mem, head, 0) } {
                    self.dev.irq_status |= 1;
                }
                continue;
            };
            let asked_ns = crate::cpu::now_nanos();
            match submit(self.grant, head, &self.req_scratch, resp_cap) {
                Ok(()) => {
                    if self.pending.is_empty() {
                        self.busy_since_ns = asked_ns;
                        if let Some(start) = &self.start {
                            start.card_asked();
                        }
                    }
                    let kind = self.req_scratch.first_chunk().copied().unwrap_or_default();
                    self.pending.push(PendingResponse {
                        head,
                        descs: resp_descs,
                        request: Request::of(u32::from_le_bytes(kind)),
                        asked_ns,
                    });
                }
                Err(err) => {
                    crate::kprintln!(
                        "[venus-gpu] submit_guest_cmd err (req={} resp_cap={}): {err}",
                        self.req_scratch.len(),
                        resp_cap
                    );
                    if unsafe { self.dev.queues[0].push_used(mem, head, 0) } {
                        self.dev.irq_status |= 1;
                    }
                }
            }
        }
    }
}
