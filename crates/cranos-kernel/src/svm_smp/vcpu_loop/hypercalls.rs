use core::sync::atomic::Ordering;

use cranos_runtime::guest_mem::GuestMemTable;
use cranos_runtime::guest_user::CopyError;
use cranos_runtime::storage_rpc::{PooledVfsReq, PooledVfsSubmit};
use cranos_runtime::vm_snapshot::{HC_SNAPSHOT_POLL, HC_SNAPSHOT_READY, SNAPSHOT_CARD_BUSY};

use super::super::channels::ProxyRequest;
use super::super::direct_vfs;
use super::super::pool;
use super::super::slots::{ExitStat, SERVICE_WAIT_US, try_app_slot_entry};
use super::super::vcpu::VcpuSliceResult;
use super::slice::{LoopAction, SliceCtx};
use crate::gpu_bridge::parking::may_copy;
use crate::storage_bridge::{HC_STORAGE_SVC_HELLO, HC_STORAGE_SVC_RECV, HC_STORAGE_SVC_SEND};
use crate::svm::{
    HC_AUDIO_RECV, HC_AUDIO_SEND, HC_CANCEL_ON_DISPLAY, HC_CANCEL_ON_UNMAP, HC_CLIPBOARD_GET,
    HC_CLIPBOARD_POLL, HC_CLIPBOARD_PUT, HC_CLOCK, HC_GPU_SVC_RECV, HC_GPU_SVC_SEND, HC_NET_RECV,
    HC_NET_SEND, HC_OPEN_INBOX_POLL, HC_OPEN_INBOX_READ, HC_SHUTDOWN, HC_SURFACE_META,
    HC_USB_NET_RECV, HC_USB_NET_SEND, HC_VENUS_PRESENT, HC_VFS_RO, HC_WINDOW_MARK,
    HC_WINDOW_META_V2, HC_WINDOW_POLL_EVENT, HC_WINDOW_POLL_V2, HC_WINDOW_PRESENT,
    HC_WINDOW_PRESENT_GVA, HC_WINDOW_PRESENT_V2, HC_WINDOW_XRGB_GVA, SAVE_CR3, SAVE_RAX, SAVE_RIP,
    VMCB_CLEAN_CR2, VMCB_NEXT_RIP, Window, handle_clipboard_get, handle_clipboard_poll,
    handle_clipboard_put, handle_gpu_svc_recv, handle_gpu_svc_send, handle_open_inbox_poll,
    handle_open_inbox_read, handle_storage_svc_hello, handle_storage_svc_recv,
    handle_storage_svc_send, handle_zygote_event, handle_zygote_hello, handle_zygote_recv,
    inject_user_page_fault, rd_u64, wr_u64,
};
use crate::zygote_bridge::{HC_ZYGOTE_EVENT, HC_ZYGOTE_HELLO, HC_ZYGOTE_RECV};

impl SliceCtx<'_, '_> {
    #[inline(always)]
    pub(super) fn handle_vmmcall(&mut self) -> LoopAction {
        let v = self.v;
        let vcpu_id = self.vcpu_id;
        let shared = self.shared;
        let notify = self.notify;

        unsafe {
            self.local_exits.inc(ExitStat::Vmmcall);
            let hc = rd_u64(v, SAVE_RAX);
            let nrip = rd_u64(v, VMCB_NEXT_RIP);
            let next_pc = if nrip != 0 {
                nrip
            } else {
                rd_u64(v, SAVE_RIP) + 3
            };
            match hc {
                HC_SHUTDOWN => {
                    shared.devices.lock().shutdown = Some(self.regs.rbx);
                    wr_u64(v, SAVE_RIP, next_pc);
                    shared.stop.store(true, Ordering::Release);
                    shared.wake_all_aps();
                    return LoopAction::Break(VcpuSliceResult::Exited);
                }
                HC_CLOCK => {
                    wr_u64(v, SAVE_RAX, crate::local_time::guest_answer(self.regs.rcx));
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_NET_SEND | HC_NET_RECV | HC_AUDIO_SEND | HC_AUDIO_RECV => {
                    let result = (|| -> Option<u64> {
                        let Window::Application(id, ..) = shared.window? else {
                            return None;
                        };
                        let len = self.regs.rcx as usize;
                        if !(1..=cranos_runtime::guest_net::MTU).contains(&len) {
                            return None;
                        }
                        let cr3 = rd_u64(v, SAVE_CR3);
                        let gpa = crate::svm_mmio::packet_page(&shared.mem, cr3, self.regs.rbx)?;
                        if hc == HC_NET_RECV || hc == HC_AUDIO_RECV {
                            shared.ensure_ram_mapped(gpa, len);
                        }
                        let (host, avail) = shared.mem.translate_chunk(gpa, len)?;
                        if avail < len {
                            return None;
                        }
                        if hc == HC_AUDIO_SEND {
                            return crate::hda::stream::packet(id, host, len);
                        }
                        if hc == HC_AUDIO_RECV {
                            let dst = core::slice::from_raw_parts_mut(host as *mut u8, len);
                            return Some(crate::audio::read_mic_pcm(id.surface, dst) as u64);
                        }
                        let page = core::slice::from_raw_parts_mut(host as *mut u8, len);
                        crate::net::guest::transfer(id, page, hc == HC_NET_SEND).map(|n| n as u64)
                    })();
                    wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_USB_NET_SEND | HC_USB_NET_RECV => {
                    let result = (|| -> Option<u64> {
                        let Window::Application(id, ..) = shared.window? else {
                            return None;
                        };
                        let len = self.regs.rcx as usize;
                        if !(1..=cranos_runtime::usb_ncm::MAX_ETH_FRAME).contains(&len) {
                            return None;
                        }
                        let cr3 = rd_u64(v, SAVE_CR3);
                        let gpa = crate::svm_mmio::packet_page(&shared.mem, cr3, self.regs.rbx)?;
                        if hc == HC_USB_NET_RECV {
                            shared.ensure_ram_mapped(gpa, len);
                        }
                        let (host, avail) = shared.mem.translate_chunk(gpa, len)?;
                        if avail < len {
                            return None;
                        }
                        let val = shared.proxy.call(
                            self.host_apic_id,
                            ProxyRequest::UsbNetTransfer {
                                id,
                                buf: host as *mut u8,
                                len,
                                send: hc == HC_USB_NET_SEND,
                            },
                            &shared.stop,
                        )?;
                        (val != u64::MAX).then_some(val)
                    })();
                    wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_WINDOW_POLL_EVENT
                | HC_WINDOW_MARK
                | HC_SURFACE_META
                | HC_WINDOW_META_V2
                | HC_WINDOW_POLL_V2
                | HC_WINDOW_PRESENT_V2
                | HC_VENUS_PRESENT
                | HC_WINDOW_PRESENT
                | HC_WINDOW_PRESENT_GVA
                | HC_WINDOW_XRGB_GVA => {
                    return self.handle_window_vmmcall(hc, next_pc);
                }
                HC_CANCEL_ON_UNMAP | HC_CANCEL_ON_DISPLAY => {
                    let accepted = matches!(
                        shared.window,
                        Some(Window::Application(id, _, None))
                            if shared.venus_grant.is_some()
                                && crate::gpu_bridge::arm_cancel_probe(
                                    id,
                                    hc == HC_CANCEL_ON_DISPLAY
                                )
                    );
                    wr_u64(v, SAVE_RAX, if accepted { 0 } else { u64::MAX });
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_GPU_SVC_SEND => {
                    let cr3 = rd_u64(v, SAVE_CR3);
                    let val = if shared.gpu_service_ctrl {
                        handle_gpu_svc_send(&shared.mem, cr3, self.regs.rbx, self.regs.rcx as usize)
                            .unwrap_or(u64::MAX)
                    } else {
                        u64::MAX
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_GPU_SVC_RECV => {
                    let cr3 = rd_u64(v, SAVE_CR3);
                    let val = if shared.gpu_service_ctrl {
                        handle_gpu_svc_recv(
                            &shared.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                            self.regs.rdx,
                        )
                        .unwrap_or(u64::MAX)
                    } else {
                        u64::MAX
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_STORAGE_SVC_HELLO | HC_STORAGE_SVC_RECV | HC_STORAGE_SVC_SEND => {
                    let handler = match hc {
                        HC_STORAGE_SVC_HELLO => handle_storage_svc_hello,
                        HC_STORAGE_SVC_RECV => handle_storage_svc_recv,
                        _ => handle_storage_svc_send,
                    };
                    if let Some(service) = shared.storage_service
                        && hc == HC_STORAGE_SVC_RECV
                        && self.regs.rcx != 0
                        && service.waits_for_next()
                    {
                        // The next request often follows at once.
                        let limit = SERVICE_WAIT_US * (shared.tsc_hz / 1_000_000).max(1);
                        let began = core::arch::x86_64::_rdtsc();
                        service.set_polling(true);
                        loop {
                            let at = core::arch::x86_64::_rdtsc();
                            if service.has_news()
                                || at.wrapping_sub(began) >= limit
                                || shared.is_stopping_or_frozen()
                                || notify.has_any_irr()
                                || self.vlapic.timer_due(at)
                                || shared.vcpu0_dev_irq_hint.load(Ordering::Acquire)
                                || shared.has_free_blk_reply()
                                || self.pool_ap_idx.is_some_and(|ap| {
                                    pool::needs_worker(at) || pool::is_worker_draining_fast(ap)
                                })
                            {
                                break;
                            }
                            core::hint::spin_loop();
                        }
                        service.set_polling(false);
                    }
                    let result = if let Some(service) = shared.storage_service {
                        handler(
                            service,
                            &shared.mem,
                            rd_u64(v, SAVE_CR3),
                            self.regs.rbx,
                            self.regs.rcx as usize,
                        )
                    } else {
                        Err(CopyError::Address)
                    };
                    match result {
                        Err(CopyError::Page(fault)) if inject_user_page_fault(v, fault) => {
                            self.vmcb_clean &= !VMCB_CLEAN_CR2;
                            crate::storage_bridge::note_page_fault(fault);
                        }
                        _ => {
                            wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    }
                }
                HC_SNAPSHOT_POLL => {
                    let id = match shared.window {
                        Some(Window::Application(id, ..)) => Some(id),
                        _ => None,
                    };
                    let order = shared
                        .pooled_slot
                        .and_then(try_app_slot_entry)
                        .map(|entry| &entry.save_order);
                    let val = crate::home_mark::guest_asks(id, order, self.regs.rbx, self.regs.rcx);
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_SNAPSHOT_READY => {
                    if !may_copy(self.regs.rcx, shared.venus_grant) {
                        wr_u64(v, SAVE_RAX, SNAPSHOT_CARD_BUSY);
                        wr_u64(v, SAVE_RIP, next_pc);
                    } else if let Some(slot_idx) = shared.pooled_slot
                        && shared
                            .snapshot_req_vcpu
                            .compare_exchange(
                                u32::MAX,
                                vcpu_id as u32,
                                Ordering::AcqRel,
                                Ordering::Acquire,
                            )
                            .is_ok()
                    {
                        let cr3 = rd_u64(v, SAVE_CR3);
                        shared
                            .snapshot_req_cookie_gva
                            .store(self.regs.rbx, Ordering::Relaxed);
                        shared
                            .snapshot_req_flags
                            .store(self.regs.rcx, Ordering::Relaxed);
                        shared.snapshot_req_cr3.store(cr3, Ordering::Relaxed);
                        shared
                            .snapshot_req_next_rip
                            .store(next_pc, Ordering::Relaxed);
                        // Original VM resumes cleanly with `rax = 0`; captured snapshot
                        // records `rax = 1` on this vCPU so restored clones know they
                        // woke up from a snapshot.
                        wr_u64(v, SAVE_RAX, 0);
                        wr_u64(v, SAVE_RIP, next_pc);
                        shared.snapshot_freeze.store(true, Ordering::Release);
                        pool::wake_running_vm_vcpus(slot_idx, Some(vcpu_id));
                        crate::smp::wake_bsp();
                        return LoopAction::Break(VcpuSliceResult::Preempted);
                    } else {
                        wr_u64(v, SAVE_RAX, u64::MAX);
                        wr_u64(v, SAVE_RIP, next_pc);
                    }
                }
                HC_ZYGOTE_HELLO => {
                    let val = if let Some(Window::Application(id, ..)) = shared.window
                        && crate::zygote_bridge::is_zygote_host(id)
                    {
                        handle_zygote_hello(id, self.regs.rbx as u32)
                    } else {
                        u64::MAX
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_ZYGOTE_RECV => {
                    let val = if let Some(Window::Application(id, ..)) = shared.window
                        && crate::zygote_bridge::is_zygote_host(id)
                    {
                        let cr3 = rd_u64(v, SAVE_CR3);
                        shared.ensure_gva_range_writable(
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                        );
                        handle_zygote_recv(
                            id,
                            &shared.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                        )
                        .unwrap_or(u64::MAX)
                    } else {
                        u64::MAX
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_ZYGOTE_EVENT => {
                    let val = if let Some(Window::Application(id, ..)) = shared.window
                        && crate::zygote_bridge::is_zygote_host(id)
                    {
                        let cr3 = rd_u64(v, SAVE_CR3);
                        handle_zygote_event(
                            id,
                            &shared.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                        )
                        .unwrap_or(u64::MAX)
                    } else {
                        u64::MAX
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_VFS_RO => {
                    let cr3 = rd_u64(v, SAVE_CR3);
                    if let Some(ap_idx) = self.pool_ap_idx
                        && let Some(slot_idx) = shared.pooled_slot
                    {
                        if let Some(Window::Application(id, ..)) = shared.window {
                            shared.ensure_gva_range_writable(
                                cr3,
                                self.regs.rbx,
                                self.regs.rcx as usize,
                            );
                            let req = PooledVfsReq {
                                vcpu_id,
                                binding: id,
                                cr3,
                                gva: self.regs.rbx,
                                len: self.regs.rcx as usize,
                                next_rip: next_pc,
                            };
                            let submit = shared.pooled_vfs.lock().submit_direct(req);
                            match submit {
                                PooledVfsSubmit::SubmittedYield => {
                                    match direct_vfs::run(slot_idx, ap_idx, shared, req) {
                                        direct_vfs::Direct::Done(ret) => {
                                            wr_u64(v, SAVE_RAX, ret);
                                            wr_u64(v, SAVE_RIP, next_pc);
                                        }
                                        direct_vfs::Direct::Desktop => {
                                            self.waiting_pooled_vfs = true;
                                            shared.start.sleeps(
                                                vcpu_id,
                                                || true,
                                                crate::cpu::now_nanos,
                                            );
                                            crate::smp::wake_bsp();
                                            return LoopAction::Break(VcpuSliceResult::Halted {
                                                deadline_tsc: None,
                                            });
                                        }
                                        direct_vfs::Direct::Ended => {
                                            wr_u64(v, SAVE_RAX, u64::MAX);
                                            wr_u64(v, SAVE_RIP, next_pc);
                                        }
                                    }
                                }
                                PooledVfsSubmit::BusyYield => {
                                    shared.start.sleeps(vcpu_id, || true, crate::cpu::now_nanos);
                                    return LoopAction::Break(VcpuSliceResult::Halted {
                                        deadline_tsc: None,
                                    });
                                }
                                PooledVfsSubmit::Aborted => {
                                    wr_u64(v, SAVE_RAX, u64::MAX);
                                    wr_u64(v, SAVE_RIP, next_pc);
                                }
                            }
                        } else {
                            wr_u64(v, SAVE_RAX, u64::MAX);
                            wr_u64(v, SAVE_RIP, next_pc);
                        }
                    } else {
                        let val = if let Some(Window::Application(id, ..)) = shared.window {
                            shared.ensure_gva_range_writable(
                                cr3,
                                self.regs.rbx,
                                self.regs.rcx as usize,
                            );
                            shared
                                .proxy
                                .call(
                                    self.host_apic_id,
                                    ProxyRequest::VfsRpc {
                                        id,
                                        mem: (&*shared.mem) as *const GuestMemTable,
                                        cr3,
                                        gva: self.regs.rbx,
                                        len: self.regs.rcx as usize,
                                    },
                                    &shared.stop,
                                )
                                .unwrap_or(u64::MAX)
                        } else {
                            u64::MAX
                        };
                        wr_u64(v, SAVE_RAX, val);
                        wr_u64(v, SAVE_RIP, next_pc);
                    }
                }
                HC_OPEN_INBOX_POLL => {
                    let cr3 = rd_u64(v, SAVE_CR3);
                    let val = if let Some(Window::Application(id, ..)) = shared.window {
                        shared.ensure_gva_range_writable(
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                        );
                        handle_open_inbox_poll(
                            id,
                            &shared.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                            self.regs.rdx,
                        )
                        .unwrap_or(u64::MAX)
                    } else {
                        u64::MAX
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_OPEN_INBOX_READ => {
                    let cr3 = rd_u64(v, SAVE_CR3);
                    let val = if let Some(Window::Application(id, ..)) = shared.window {
                        shared.ensure_gva_range_writable(
                            cr3,
                            self.regs.rbx,
                            self.regs.rdx as usize,
                        );
                        handle_open_inbox_read(
                            id,
                            &shared.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx,
                            self.regs.rdx,
                        )
                        .unwrap_or(u64::MAX)
                    } else {
                        u64::MAX
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_CLIPBOARD_PUT => {
                    let cr3 = rd_u64(v, SAVE_CR3);
                    let val = if let Some(Window::Application(id, ..)) = shared.window {
                        handle_clipboard_put(
                            id,
                            &shared.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                        )
                        .unwrap_or(u64::MAX)
                    } else {
                        u64::MAX
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_CLIPBOARD_POLL => {
                    let val = if let Some(Window::Application(id, ..)) = shared.window {
                        handle_clipboard_poll(id)
                    } else {
                        0
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                HC_CLIPBOARD_GET => {
                    let cr3 = rd_u64(v, SAVE_CR3);
                    let val = if let Some(Window::Application(id, ..)) = shared.window {
                        shared.ensure_gva_range_writable(
                            cr3,
                            self.regs.rbx,
                            self.regs.rdx as usize,
                        );
                        handle_clipboard_get(
                            id,
                            &shared.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx,
                            self.regs.rdx,
                        )
                        .unwrap_or(u64::MAX)
                    } else {
                        u64::MAX
                    };
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
                _ => {
                    shared.stop.store(true, Ordering::Release);
                    shared.wake_all_aps();
                    return LoopAction::Break(VcpuSliceResult::Exited);
                }
            }
        }
        LoopAction::Continue
    }
}
