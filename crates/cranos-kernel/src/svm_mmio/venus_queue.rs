//! Non-blocking VirtIO 1.2 `virtio-gpu` Venus (`capset 4`) MMIO device (`0xD000_3000`, IRQ 7).
//!
//! Advertises `VIRTIO_GPU_F_VIRGL | VIRTIO_GPU_F_RESOURCE_BLOB | VIRTIO_GPU_F_CONTEXT_INIT`,
//! VirtIO 1.2 `SHM` (`VIRTIO_GPU_SHM_ID_HOST_VISIBLE = 1`), and [`VirtioGpuConfig::for_venus_client`].
//! Descriptors complete asynchronously once the GPU-service micro-VM replies and any associated
//! [`GuestNptAction`] has been applied to this app guest's own `NptTable`.

use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec::Vec;

use cranos_runtime::gpu_service::{ClientGrant, ShmWindow, VENUS_GUEST_FEATURES};
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    VenusRespDescs, venus_chain_sizes_valid, venus_reply_chunk_len, venus_used_ring_bytes,
};
use cranos_runtime::npt_plan::NptDiff;
use cranos_runtime::start_record::{Request, StartRecord};
use cranos_runtime::venus_bridge::{
    CTRL_HDR_BYTES, GuestNptAction, MAX_PENDING_PER_CLIENT, VenusBridge, VirtioGpuConfig,
};

use super::{SplitQueue, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, VirtioMmioDev};
use crate::npt::NptTable;

const VIRTIO_DEV_GPU: u32 = 16;
const MAX_VENUS_REQ_BYTES: usize = 1024 * 1024;

struct PendingResponse {
    head: u16,
    descs: VenusRespDescs,
    request: Request,
    asked_ns: u64,
}

pub(super) struct VenusDevice {
    pub(super) dev: VirtioMmioDev,
    grant: ClientGrant,
    shm: ShmWindow,
    shm_sel: u32,
    config: VirtioGpuConfig,
    pending: Vec<PendingResponse>,
    req_scratch: Vec<u8>,
    reply_scratch: Vec<u8>,
    local_only: bool,
    pub(super) start: Option<Arc<StartRecord>>,
    /// The time since which at least one request has no answer.
    busy_since_ns: u64,
}

impl VenusDevice {
    pub(super) fn new(grant: ClientGrant, shm: ShmWindow, local_only: bool) -> Self {
        Self {
            dev: VirtioMmioDev::new(VIRTIO_DEV_GPU, VENUS_GUEST_FEATURES, 2),
            grant,
            shm,
            shm_sel: 0,
            config: VirtioGpuConfig::for_venus_client(local_only, cfg!(feature = "venus-output")),
            pending: Vec::with_capacity(8),
            req_scratch: Vec::new(),
            reply_scratch: Vec::new(),
            local_only,
            start: None,
            busy_since_ns: 0,
        }
    }

    pub(super) const fn grant(&self) -> ClientGrant {
        self.grant
    }

    pub(super) fn read32(&self, off: u32) -> u32 {
        match off {
            0x0B0 | 0x0B4 | 0x0B8 | 0x0BC => self.shm.read_mmio_reg(self.shm_sel, off),
            0x100..=0x110 => self.config.read_mmio_reg(off),
            _ => self.dev.read32(off, 0),
        }
    }

    pub(super) unsafe fn write32(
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

    pub(super) const fn is_local_only(&self) -> bool {
        self.local_only
    }

    pub(super) unsafe fn pump_completions(
        &mut self,
        npt: &mut NptTable,
        mut flush_tlb: impl FnMut(),
        mut alloc_frame: impl FnMut() -> Option<u64>,
        mem: &GuestMemTable,
        mut local_bridge: Option<&mut VenusBridge>,
    ) -> bool {
        let mut progressed = false;
        loop {
            let done = if self.local_only {
                let Some(bridge) = local_bridge.as_deref_mut() else {
                    break;
                };
                bridge.pop_guest_completion_vec(self.grant, &mut self.reply_scratch)
            } else {
                crate::gpu_bridge::pop_guest_completion_into_vec(
                    self.grant,
                    &mut self.reply_scratch,
                )
            };
            let Some((token, npt_action)) = done else {
                break;
            };
            let mut npt_ok = true;
            if let Some(action) = npt_action {
                match action {
                    GuestNptAction::Map(spans) => {
                        let diff = NptDiff {
                            unmap_guest_ranges: Vec::new(),
                            map_spans: spans,
                        };
                        if let Err(err) = npt.apply_diff(&diff, &mut flush_tlb) {
                            crate::kprintln!("[venus-npt] apply_diff failed: {err}");
                            npt_ok = false;
                        }
                    }
                    GuestNptAction::Unmap {
                        revocation_id,
                        guest_range,
                    } => {
                        let diff = NptDiff {
                            unmap_guest_ranges: alloc::vec![guest_range],
                            map_spans: Vec::new(),
                        };
                        if npt.apply_diff(&diff, &mut flush_tlb).is_ok() {
                            if let Some(bridge) = local_bridge.as_deref_mut() {
                                let _ = bridge.confirm_guest_npt_unmapped(revocation_id);
                            } else {
                                crate::gpu_bridge::confirm_guest_npt_unmapped(revocation_id);
                            }
                        } else {
                            if let Some(bridge) = local_bridge.as_deref_mut() {
                                bridge.quarantine_guest_npt_unmap(revocation_id);
                            } else {
                                crate::gpu_bridge::quarantine_guest_npt_unmap(revocation_id);
                            }
                            npt_ok = false;
                        }
                    }
                }
            }
            if token == u16::MAX {
                // Control-plane forced unmap after worker crash (no guest descriptor to complete).
                progressed = true;
                continue;
            }
            let Some(pos) = self.pending.iter().position(|p| p.head == token) else {
                continue;
            };
            let pending = self.pending.swap_remove(pos);
            if !npt_ok && self.reply_scratch.len() >= 4 {
                // Replace response opcode with VIRTIO_GPU_RESP_ERR_UNSPEC if NPT map failed.
                self.reply_scratch[0..4].copy_from_slice(
                    &cranos_runtime::venus_bridge::VIRTIO_GPU_RESP_ERR_UNSPEC.to_le_bytes(),
                );
            }
            let desc_slice = pending.descs.as_slice();
            for &(addr, len) in desc_slice {
                let _ =
                    npt.ensure_ram_range_writable_with(addr, len, &mut alloc_frame, &mut flush_tlb);
            }
            if self.dev.queues[0].ready && self.dev.queues[0].num > 0 {
                let used_bytes = venus_used_ring_bytes(self.dev.queues[0].num);
                let _ = npt.ensure_ram_range_writable_with(
                    self.dev.queues[0].device,
                    used_bytes,
                    &mut alloc_frame,
                    &mut flush_tlb,
                );
            }
            let written = unsafe { write_reply_descs(desc_slice, &self.reply_scratch, mem) };
            if unsafe { self.dev.queues[0].push_used(mem, pending.head, written) } {
                self.dev.irq_status |= 1;
                progressed = true;
            }
            if let Some(start) = self.start.as_ref().filter(|start| !start.is_over()) {
                let now = crate::cpu::now_nanos();
                start.requested(pending.request, now.saturating_sub(pending.asked_ns));
                if self.pending.is_empty() {
                    start.card_worked(now.saturating_sub(self.busy_since_ns));
                }
            }
        }
        progressed
    }
}

unsafe fn read_venus_chain(
    q: &SplitQueue,
    head: u16,
    mem: &GuestMemTable,
    req: &mut Vec<u8>,
) -> Option<(VenusRespDescs, usize)> {
    let layout = mem.layout();
    req.clear();
    let mut resp_descs = VenusRespDescs::new();
    let mut resp_cap = 0usize;
    let mut seen_write = false;
    let mut idx = head;
    for _ in 0..q.num {
        let (addr, len, flags, next) = unsafe { q.read_desc(mem, idx) }?;
        let len_usize = len as usize;
        if len_usize == 0 {
            return None;
        }
        layout.gpa_to_offset(addr, len_usize)?;
        let is_write = (flags & VRING_DESC_F_WRITE) != 0;
        if is_write {
            seen_write = true;
            resp_cap = resp_cap.checked_add(len_usize)?;
            resp_descs.push(addr, len_usize);
        } else {
            if seen_write || req.len().checked_add(len_usize)? > MAX_VENUS_REQ_BYTES {
                return None;
            }
            let start = req.len();
            req.resize(start + len_usize, 0);
            if !unsafe { mem.read_bytes(addr, &mut req[start..]) } {
                return None;
            }
        }
        if (flags & VRING_DESC_F_NEXT) == 0 {
            break;
        }
        idx = next;
    }
    if !venus_chain_sizes_valid(req.len(), resp_cap, CTRL_HDR_BYTES) {
        return None;
    }
    Some((resp_descs, resp_cap))
}

unsafe fn write_reply_descs(descs: &[(u64, usize)], reply: &[u8], mem: &GuestMemTable) -> u32 {
    let mut off = 0usize;
    for &(addr, len) in descs {
        if off >= reply.len() {
            break;
        }
        let chunk = venus_reply_chunk_len(reply.len(), off, len);
        if unsafe { mem.write_bytes(addr, &reply[off..off + chunk]) } {
            off += chunk;
        } else {
            break;
        }
    }
    off as u32
}
