use alloc::vec::Vec;

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::venus_used_ring_bytes;
use cranos_runtime::npt_plan::NptDiff;
use cranos_runtime::venus_bridge::{GuestNptAction, VIRTIO_GPU_RESP_ERR_UNSPEC, VenusBridge};

use crate::npt::NptTable;

use super::chain::write_reply_descs;
use super::device::VenusDevice;

fn apply_npt_action(
    action: GuestNptAction,
    npt: &mut NptTable,
    flush_tlb: &mut impl FnMut(),
    local_bridge: &mut Option<&mut VenusBridge>,
) -> bool {
    match action {
        GuestNptAction::Map(spans) => {
            let diff = NptDiff {
                unmap_guest_ranges: Vec::new(),
                map_spans: spans,
            };
            if let Err(err) = npt.apply_diff(&diff, flush_tlb) {
                crate::kprintln!("[venus-npt] apply_diff failed: {err}");
                return false;
            }
            true
        }
        GuestNptAction::Unmap {
            revocation_id,
            guest_range,
        } => {
            let diff = NptDiff {
                unmap_guest_ranges: alloc::vec![guest_range],
                map_spans: Vec::new(),
            };
            if npt.apply_diff(&diff, flush_tlb).is_ok() {
                if let Some(bridge) = local_bridge.as_deref_mut() {
                    let _ = bridge.confirm_guest_npt_unmapped(revocation_id);
                } else {
                    crate::gpu_bridge::confirm_guest_npt_unmapped(revocation_id);
                }
                true
            } else {
                if let Some(bridge) = local_bridge.as_deref_mut() {
                    bridge.quarantine_guest_npt_unmap(revocation_id);
                } else {
                    crate::gpu_bridge::quarantine_guest_npt_unmap(revocation_id);
                }
                false
            }
        }
    }
}

impl VenusDevice {
    pub(in super::super) unsafe fn pump_completions(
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
            let npt_ok = match npt_action {
                Some(action) => apply_npt_action(action, npt, &mut flush_tlb, &mut local_bridge),
                None => true,
            };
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
                self.reply_scratch[0..4].copy_from_slice(&VIRTIO_GPU_RESP_ERR_UNSPEC.to_le_bytes());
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
