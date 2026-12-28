use alloc::vec::Vec;

use crate::storage_bridge::Service;
use cranos_runtime::gpu_service::ClientGrant;
use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::decode_le_u32_batch;
use cranos_runtime::virtio_balloon::{
    BALLOON_NUM_QUEUES, BALLOON_VQ_DEFLATE, BALLOON_VQ_INFLATE, BALLOON_VQ_REPORTING,
    BalloonTracker,
};

use super::device::{
    MAX_QUEUE_SIZE, VRING_DESC_F_NEXT, VRING_DESC_F_WRITE, VirtioMmioDev, next_request,
};

#[derive(Clone, Copy)]
pub(super) enum GpuCtrlRole {
    Service,
    GuestNvenc(ClientGrant),
    GuestVrBus(ClientGrant),
    StorageBell(&'static Service),
}

unsafe fn write_wake_byte(
    dev: &mut VirtioMmioDev,
    mem: &GuestMemTable,
    ensure_ram: &mut impl FnMut(u64, usize) -> bool,
) -> bool {
    let Some(head) = (unsafe { next_request(&mut dev.queues[0], mem, ensure_ram) }) else {
        return false;
    };
    let mut idx = head;
    let mut wrote = false;
    for _ in 0..MAX_QUEUE_SIZE {
        let Some((addr, len, flags, next)) = (unsafe { dev.queues[0].read_desc(mem, idx) }) else {
            break;
        };
        if (flags & VRING_DESC_F_WRITE) != 0
            && len > 0
            && mem.layout().gpa_to_offset(addr, 1).is_some()
        {
            ensure_ram(addr, 1);
            if unsafe { mem.write_u8(addr, 0) } {
                wrote = true;
                break;
            }
        }
        if (flags & VRING_DESC_F_NEXT) == 0 {
            break;
        }
        idx = next;
    }
    if !wrote {
        dev.queues[0].give_back();
        return false;
    }
    if unsafe { dev.queues[0].push_used(mem, head, 1) } {
        dev.irq_status |= 1;
        return true;
    }
    false
}

pub(super) unsafe fn pump_console_ctrl(
    dev: &mut VirtioMmioDev,
    role: GpuCtrlRole,
    mem: &GuestMemTable,
    ensure_ram: &mut impl FnMut(u64, usize) -> bool,
) -> bool {
    if (dev.status & 4) == 0 {
        return false;
    }
    if matches!(role, GpuCtrlRole::Service) && !crate::gpu_bridge::is_service_ready() {
        return false;
    }
    if matches!(role, GpuCtrlRole::Service) && crate::gpu_bridge::is_service_hypercall_active() {
        if !crate::gpu_bridge::has_service_hypercall_wake() {
            return false;
        }
        let rang = unsafe { write_wake_byte(dev, mem, ensure_ram) };
        if rang {
            crate::gpu_bridge::clear_service_hypercall_wake();
        }
        return rang;
    }
    if let GpuCtrlRole::StorageBell(service) = role {
        return service.ring(|| unsafe { write_wake_byte(dev, mem, ensure_ram) });
    }
    let mut progressed = false;
    let mut budget = MAX_QUEUE_SIZE;
    while budget > 0 {
        budget -= 1;
        let has_tx = match role {
            GpuCtrlRole::Service => crate::gpu_bridge::service_port_ready(),
            GpuCtrlRole::GuestNvenc(grant) => crate::gpu_bridge::has_guest_nvenc_tx(grant),
            GpuCtrlRole::GuestVrBus(grant) => crate::gpu_bridge::has_guest_vr_bus_tx(grant),
            GpuCtrlRole::StorageBell(_) => false,
        };
        if !has_tx {
            break;
        }
        let Some(head) = (unsafe { next_request(&mut dev.queues[0], mem, ensure_ram) }) else {
            break;
        };
        let mut idx = head;
        let mut written = 0u32;
        let mut got_any = false;
        for _ in 0..MAX_QUEUE_SIZE {
            let Some((addr, len, flags, next)) = (unsafe { dev.queues[0].read_desc(mem, idx) })
            else {
                break;
            };
            if (flags & VRING_DESC_F_WRITE) != 0 && len > 0 {
                let cap = (len as usize).min(64 * 1024);
                if mem.layout().gpa_to_offset(addr, cap).is_some() {
                    ensure_ram(addr, cap);
                    let _ = unsafe {
                        mem.visit_for_write(addr, cap, |hpa, avail| {
                            let dst = core::slice::from_raw_parts_mut(hpa as *mut u8, avail);
                            let n = match role {
                                GpuCtrlRole::Service => {
                                    crate::gpu_bridge::drain_service_tx_into(dst)
                                }
                                GpuCtrlRole::GuestNvenc(grant) => {
                                    crate::gpu_bridge::drain_guest_nvenc_tx_into(grant, dst)
                                }
                                GpuCtrlRole::GuestVrBus(grant) => {
                                    crate::gpu_bridge::drain_guest_vr_bus_tx_into(grant, dst)
                                }
                                GpuCtrlRole::StorageBell(_) => 0,
                            };
                            if n > 0 {
                                written = written.saturating_add(n as u32);
                                got_any = true;
                            }
                            n == avail
                        })
                    };
                }
            }
            if (flags & VRING_DESC_F_NEXT) == 0 {
                break;
            }
            idx = next;
        }
        if !got_any {
            dev.queues[0].give_back();
            break;
        }
        if unsafe { dev.queues[0].push_used(mem, head, written) } {
            dev.irq_status |= 1;
            progressed = true;
        }
    }
    progressed
}

pub(super) unsafe fn service_gpu_ctrl_tx(
    dev: &mut VirtioMmioDev,
    role: GpuCtrlRole,
    mem: &GuestMemTable,
    ensure_ram: &mut impl FnMut(u64, usize) -> bool,
) {
    let mut budget = MAX_QUEUE_SIZE;
    while budget > 0 {
        budget -= 1;
        let Some(head) = (unsafe { next_request(&mut dev.queues[1], mem, ensure_ram) }) else {
            break;
        };
        let mut idx = head;
        for _ in 0..MAX_QUEUE_SIZE {
            let Some((addr, len, flags, next)) = (unsafe { dev.queues[1].read_desc(mem, idx) })
            else {
                break;
            };
            if (flags & VRING_DESC_F_WRITE) == 0 && len > 0 {
                let _ = unsafe {
                    mem.visit_chunks(addr, len as usize, |hpa, avail| {
                        let slice = core::slice::from_raw_parts(hpa as *const u8, avail);
                        match role {
                            GpuCtrlRole::Service => {
                                let was_ready = crate::gpu_bridge::is_service_ready();
                                if let Err(err) = crate::gpu_bridge::push_service_rx(slice) {
                                    crate::kprintln!("[gpu-service] rx decode error: {err}");
                                } else if !was_ready && crate::gpu_bridge::is_service_ready() {
                                    crate::kprintln!("[gpu-service] OP_HELLO ready on 0xD000_5000");
                                }
                                while let Some(err) = crate::gpu_bridge::take_last_error() {
                                    crate::kprintln!("[venus-bridge] {err}");
                                }
                            }
                            GpuCtrlRole::GuestNvenc(grant) => {
                                if let Err(err) =
                                    crate::gpu_bridge::push_guest_nvenc_rx(grant, slice)
                                {
                                    crate::kprintln!("[nvenc-guest] rx error: {err}");
                                }
                            }
                            GpuCtrlRole::GuestVrBus(grant) => {
                                if let Err(err) =
                                    crate::gpu_bridge::push_guest_vr_bus_rx(grant, slice)
                                {
                                    crate::kprintln!("[vr-bus] rx error: {err}");
                                }
                            }
                            GpuCtrlRole::StorageBell(_) => {}
                        }
                        true
                    })
                };
            }
            if (flags & VRING_DESC_F_NEXT) == 0 {
                break;
            }
            idx = next;
        }
        if unsafe { dev.queues[1].push_used(mem, head, 0) } {
            dev.irq_status |= 1;
        }
    }
}

pub(super) unsafe fn service_balloon_queue(
    dev: &mut VirtioMmioDev,
    tracker: &mut BalloonTracker,
    reclaims: &mut Vec<u64>,
    qidx: usize,
    mem: &GuestMemTable,
    ensure_ram: &mut impl FnMut(u64, usize) -> bool,
) {
    if qidx >= BALLOON_NUM_QUEUES {
        return;
    }
    let mut pfn_buf = [0u32; 256];
    let mut byte_buf = [0u8; 256 * 4];
    let mut budget = MAX_QUEUE_SIZE;
    while budget > 0 {
        budget -= 1;
        let Some(head) = (unsafe { next_request(&mut dev.queues[qidx], mem, ensure_ram) }) else {
            break;
        };
        let mut idx = head;
        for _ in 0..MAX_QUEUE_SIZE {
            let Some((addr, len, flags, next)) = (unsafe { dev.queues[qidx].read_desc(mem, idx) })
            else {
                break;
            };
            match qidx {
                BALLOON_VQ_INFLATE | BALLOON_VQ_DEFLATE if (flags & VRING_DESC_F_WRITE) == 0 => {
                    let count = (len as usize) / 4;
                    let mut off = 0usize;
                    while off < count {
                        let batch = (count - off).min(pfn_buf.len());
                        let byte_len = batch * 4;
                        if !unsafe {
                            mem.read_bytes(
                                addr.saturating_add((off * 4) as u64),
                                &mut byte_buf[..byte_len],
                            )
                        } {
                            break;
                        }
                        let decoded =
                            decode_le_u32_batch(&byte_buf[..byte_len], &mut pfn_buf[..batch]);
                        if qidx == BALLOON_VQ_INFLATE {
                            tracker.inflate_pfns(&pfn_buf[..decoded], reclaims);
                        } else {
                            tracker.deflate_pfns(&pfn_buf[..decoded]);
                        }
                        off += batch;
                    }
                }
                BALLOON_VQ_REPORTING => {
                    tracker.report_free_range(addr, u64::from(len), reclaims);
                }
                _ => {}
            }
            if (flags & VRING_DESC_F_NEXT) == 0 {
                break;
            }
            idx = next;
        }
        if unsafe { dev.queues[qidx].push_used(mem, head, 0) } {
            dev.irq_status |= 1;
        }
    }
}
