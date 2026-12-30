use core::sync::atomic::Ordering;

use cranos_runtime::guest_user::CopyError;
use cranos_runtime::vfs_bridge::END_REQUEST_HANGS;
use cranos_runtime::vm_snapshot::{HC_SNAPSHOT_POLL, HC_SNAPSHOT_READY, SNAPSHOT_CARD_BUSY};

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
use crate::svm_smp::direct_vfs;
use crate::svm_smp::slots::ExitStat;
use crate::svm_smp::vcpu::VcpuSliceResult;
use crate::svm_smp::vcpu_loop::slice::{LoopAction, SliceCtx};
use crate::zygote_bridge::{HC_ZYGOTE_EVENT, HC_ZYGOTE_HELLO, HC_ZYGOTE_RECV};

use super::snapshot::SnapshotReady;
use super::transfer::PacketBuf;

pub(super) enum VmmcallOutcome {
    Reply(u64),
    ContinueNoAdvance,
    Break(VcpuSliceResult),
}

fn answer_len_for_hc(hc: u64, rcx: u64, rdx: u64) -> usize {
    match hc {
        HC_ZYGOTE_RECV | HC_VFS_RO | HC_OPEN_INBOX_POLL => rcx as usize,
        HC_OPEN_INBOX_READ | HC_CLIPBOARD_GET => rdx as usize,
        _ => 0,
    }
}

impl SliceCtx<'_, '_> {
    #[inline(always)]
    pub(in crate::svm_smp::vcpu_loop) fn handle_vmmcall(&mut self) -> LoopAction {
        let v = self.v;
        let shared = self.shared;
        let rbx = self.regs.rbx;

        unsafe {
            self.local_exits.inc(ExitStat::Vmmcall);
            let hc = rd_u64(v, SAVE_RAX);
            let nrip = rd_u64(v, VMCB_NEXT_RIP);
            let next_pc = if nrip != 0 {
                nrip
            } else {
                rd_u64(v, SAVE_RIP) + 3
            };
            // The answer of these calls goes into a range of the guest. Without memory for it the call runs again after the
            // pause, as an instruction after a page fault does.
            let answer = answer_len_for_hc(hc, self.regs.rcx, self.regs.rdx);
            if !shared.ensure_gva_range_writable(rd_u64(v, SAVE_CR3), rbx, answer) {
                return LoopAction::Continue;
            }
            let outcome = match hc {
                HC_SHUTDOWN => {
                    if rbx == END_REQUEST_HANGS
                        && let Some(service) = shared.storage_service
                    {
                        service.request_hangs();
                    }
                    shared.devices.lock().shutdown = Some(rbx);
                    wr_u64(v, SAVE_RIP, next_pc);
                    shared.stop.store(true, Ordering::Release);
                    shared.wake_all_aps();
                    return LoopAction::Break(VcpuSliceResult::Exited);
                }
                HC_CLOCK => VmmcallOutcome::Reply(crate::local_time::guest_answer(self.regs.rcx)),
                HC_NET_SEND | HC_NET_RECV | HC_AUDIO_SEND | HC_AUDIO_RECV => {
                    let is_recv = hc == HC_NET_RECV || hc == HC_AUDIO_RECV;
                    match self.resolve_packet_buf(cranos_runtime::guest_net::MTU, is_recv, || {
                        crate::svm_mmio::packet_page(&shared.mem, rd_u64(v, SAVE_CR3), rbx)
                    }) {
                        PacketBuf::NeedsRam => VmmcallOutcome::ContinueNoAdvance,
                        PacketBuf::Invalid => VmmcallOutcome::Reply(u64::MAX),
                        PacketBuf::Mapped { id, host, len } => {
                            let val = if hc == HC_AUDIO_SEND {
                                crate::hda::stream::packet(id, host, len)
                            } else if hc == HC_AUDIO_RECV {
                                let dst = core::slice::from_raw_parts_mut(host as *mut u8, len);
                                Some(crate::audio::read_mic_pcm(id.surface, dst) as u64)
                            } else {
                                let page = core::slice::from_raw_parts_mut(host as *mut u8, len);
                                crate::net::guest::transfer(id, page, hc == HC_NET_SEND)
                                    .map(|n| n as u64)
                            };
                            VmmcallOutcome::Reply(val.unwrap_or(u64::MAX))
                        }
                    }
                }
                HC_USB_NET_SEND | HC_USB_NET_RECV => self
                    .handle_usb_net_vmmcall(hc == HC_USB_NET_SEND, || {
                        crate::svm_mmio::packet_page(&shared.mem, rd_u64(v, SAVE_CR3), rbx)
                    }),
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
                    VmmcallOutcome::Reply(self.handle_cancel_probe(hc == HC_CANCEL_ON_DISPLAY))
                }
                HC_GPU_SVC_SEND | HC_GPU_SVC_RECV => {
                    let val = if shared.gpu_service_ctrl {
                        let cr3 = rd_u64(v, SAVE_CR3);
                        let res = if hc == HC_GPU_SVC_SEND {
                            handle_gpu_svc_send(&shared.mem, cr3, rbx, self.regs.rcx as usize)
                        } else {
                            handle_gpu_svc_recv(
                                &shared.mem,
                                cr3,
                                rbx,
                                self.regs.rcx as usize,
                                self.regs.rdx,
                            )
                        };
                        res.unwrap_or(u64::MAX)
                    } else {
                        u64::MAX
                    };
                    VmmcallOutcome::Reply(val)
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
                        self.wait_for_storage_news(service, || core::arch::x86_64::_rdtsc());
                    }
                    let result = if let Some(service) = shared.storage_service {
                        handler(
                            service,
                            &shared.mem,
                            rd_u64(v, SAVE_CR3),
                            rbx,
                            self.regs.rcx as usize,
                        )
                    } else {
                        Err(CopyError::Address)
                    };
                    match result {
                        Err(CopyError::Page(fault)) if inject_user_page_fault(v, fault) => {
                            self.vmcb_clean &= !VMCB_CLEAN_CR2;
                            crate::storage_bridge::note_page_fault(fault);
                            VmmcallOutcome::ContinueNoAdvance
                        }
                        _ => VmmcallOutcome::Reply(result.unwrap_or(u64::MAX)),
                    }
                }
                HC_SNAPSHOT_POLL => VmmcallOutcome::Reply(self.handle_snapshot_poll()),
                HC_SNAPSHOT_READY => {
                    match self.prepare_snapshot_ready(rd_u64(v, SAVE_CR3), next_pc) {
                        SnapshotReady::CardBusy => VmmcallOutcome::Reply(SNAPSHOT_CARD_BUSY),
                        SnapshotReady::Rejected => VmmcallOutcome::Reply(u64::MAX),
                        SnapshotReady::Freeze { slot_idx } => {
                            // Original VM resumes cleanly with `rax = 0`; captured snapshot
                            // records `rax = 1` on this vCPU so restored clones know they
                            // woke up from a snapshot.
                            wr_u64(v, SAVE_RAX, 0);
                            wr_u64(v, SAVE_RIP, next_pc);
                            self.commit_snapshot_freeze(slot_idx);
                            return LoopAction::Break(VcpuSliceResult::Preempted);
                        }
                    }
                }
                HC_ZYGOTE_HELLO => {
                    let val = match shared.window {
                        Some(Window::Application(id, ..))
                            if crate::zygote_bridge::is_zygote_host(id) =>
                        {
                            handle_zygote_hello(id, rbx as u32)
                        }
                        _ => u64::MAX,
                    };
                    VmmcallOutcome::Reply(val)
                }
                HC_ZYGOTE_RECV | HC_ZYGOTE_EVENT => {
                    let val = match shared.window {
                        Some(Window::Application(id, ..))
                            if crate::zygote_bridge::is_zygote_host(id) =>
                        {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let res = if hc == HC_ZYGOTE_RECV {
                                handle_zygote_recv(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    rbx,
                                    self.regs.rcx as usize,
                                )
                            } else {
                                handle_zygote_event(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    rbx,
                                    self.regs.rcx as usize,
                                )
                            };
                            res.unwrap_or(u64::MAX)
                        }
                        _ => u64::MAX,
                    };
                    VmmcallOutcome::Reply(val)
                }
                HC_VFS_RO => self.handle_vfs_ro_vmmcall(
                    rd_u64(v, SAVE_CR3),
                    next_pc,
                    |slot_idx, ap_idx, req| direct_vfs::run(slot_idx, ap_idx, shared, req),
                ),
                HC_OPEN_INBOX_POLL | HC_OPEN_INBOX_READ | HC_CLIPBOARD_PUT | HC_CLIPBOARD_POLL
                | HC_CLIPBOARD_GET => {
                    let val = match shared.window {
                        Some(Window::Application(id, ..)) if hc == HC_CLIPBOARD_POLL => {
                            handle_clipboard_poll(id)
                        }
                        Some(Window::Application(id, ..)) => {
                            let cr3 = rd_u64(v, SAVE_CR3);
                            let res = match hc {
                                HC_OPEN_INBOX_POLL => handle_open_inbox_poll(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    rbx,
                                    self.regs.rcx as usize,
                                    self.regs.rdx,
                                ),
                                HC_OPEN_INBOX_READ => handle_open_inbox_read(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    rbx,
                                    self.regs.rcx,
                                    self.regs.rdx,
                                ),
                                HC_CLIPBOARD_PUT => handle_clipboard_put(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    rbx,
                                    self.regs.rcx as usize,
                                ),
                                _ => handle_clipboard_get(
                                    id,
                                    &shared.mem,
                                    cr3,
                                    rbx,
                                    self.regs.rcx,
                                    self.regs.rdx,
                                ),
                            };
                            res.unwrap_or(u64::MAX)
                        }
                        _ if hc == HC_CLIPBOARD_POLL => 0,
                        _ => u64::MAX,
                    };
                    VmmcallOutcome::Reply(val)
                }
                _ => {
                    shared.stop.store(true, Ordering::Release);
                    shared.wake_all_aps();
                    return LoopAction::Break(VcpuSliceResult::Exited);
                }
            };
            match outcome {
                VmmcallOutcome::Reply(val) => {
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                    LoopAction::Continue
                }
                VmmcallOutcome::ContinueNoAdvance => LoopAction::Continue,
                VmmcallOutcome::Break(res) => LoopAction::Break(res),
            }
        }
    }
}
