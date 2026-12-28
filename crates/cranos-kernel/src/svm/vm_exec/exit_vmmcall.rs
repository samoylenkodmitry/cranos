use cranos_runtime::guest::Window;

use super::super::hw::*;
use super::super::hypercalls::*;
use super::state::{StepOutcome, VmExecState};

impl VmExecState<'_> {
    pub(super) fn handle_exit_vmmcall(&mut self) -> StepOutcome {
        let v = self.pages.vmcb_pa;
        let hc = unsafe { rd_u64(v, SAVE_RAX) };
        let nrip = unsafe { rd_u64(v, VMCB_NEXT_RIP) };
        let next_pc = if nrip != 0 {
            nrip
        } else {
            unsafe { rd_u64(v, SAVE_RIP) + 3 }
        };
        match hc {
            HC_CLOCK => unsafe {
                wr_u64(v, SAVE_RAX, crate::local_time::guest_answer(self.regs.rcx));
                wr_u64(v, SAVE_RIP, next_pc);
            },
            HC_NET_SEND | HC_NET_RECV | HC_AUDIO_SEND | HC_AUDIO_RECV => {
                let result = (|| -> Option<u64> {
                    let Window::Application(id, ..) = self.window? else {
                        return None;
                    };
                    let len = self.regs.rcx as usize;
                    if !(1..=cranos_runtime::guest_net::MTU).contains(&len) {
                        return None;
                    }
                    let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                    let gpa =
                        unsafe { crate::svm_mmio::packet_page(&self.mem, cr3, self.regs.rbx) }?;
                    if hc == HC_NET_RECV || hc == HC_AUDIO_RECV {
                        self.ensure_gpa_writable(gpa, len);
                    }
                    let (host, avail) = self.mem.translate_chunk(gpa, len)?;
                    if avail < len {
                        return None;
                    }
                    if hc == HC_AUDIO_SEND {
                        return unsafe { crate::hda::stream::packet(id, host, len) };
                    }
                    if hc == HC_AUDIO_RECV {
                        let dst = unsafe { core::slice::from_raw_parts_mut(host as *mut u8, len) };
                        return Some(crate::audio::read_mic_pcm(id.surface, dst) as u64);
                    }
                    let page = unsafe { core::slice::from_raw_parts_mut(host as *mut u8, len) };
                    crate::net::guest::transfer(id, page, hc == HC_NET_SEND).map(|n| n as u64)
                })();
                unsafe {
                    wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_VFS_RO => {
                let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                let len = (self.regs.rcx as usize)
                    .min(cranos_runtime::vfs_bridge::MAX_VFS_BULK_BUF_BYTES);
                if matches!(self.window, Some(Window::Application(..))) {
                    self.ensure_user_writable(cr3, self.regs.rbx, len);
                }
                let result = (|| -> Option<u64> {
                    let Window::Application(id, ..) = self.window? else {
                        return None;
                    };
                    unsafe {
                        handle_vfs_ro_hypercall(
                            id,
                            &self.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                        )
                    }
                })();
                unsafe {
                    wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_USB_NET_SEND | HC_USB_NET_RECV => {
                let result = (|| -> Option<u64> {
                    let Window::Application(id, ..) = self.window? else {
                        return None;
                    };
                    let len = self.regs.rcx as usize;
                    if !(1..=cranos_runtime::usb_ncm::MAX_ETH_FRAME).contains(&len) {
                        return None;
                    }
                    let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                    let gpa =
                        unsafe { crate::svm_mmio::packet_page(&self.mem, cr3, self.regs.rbx) }?;
                    if hc == HC_USB_NET_RECV {
                        self.ensure_gpa_writable(gpa, len);
                    }
                    let (host, avail) = self.mem.translate_chunk(gpa, len)?;
                    if avail < len {
                        return None;
                    }
                    let page = unsafe { core::slice::from_raw_parts_mut(host as *mut u8, len) };
                    if hc == HC_USB_NET_RECV
                        && crate::net::usb::is_owner(id)
                        && !crate::net::usb::readable(id)
                    {
                        crate::xhci::poll_transfers_only();
                    }
                    let res = crate::net::usb::transfer(id, page, hc == HC_USB_NET_SEND)
                        .map(|n| n as u64);
                    if hc == HC_USB_NET_SEND && matches!(res, Some(n) if n > 0) {
                        crate::xhci::pump_usb_net();
                    }
                    res
                })();
                unsafe {
                    wr_u64(v, SAVE_RAX, result.unwrap_or(u64::MAX));
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_GPU_SVC_SEND => {
                let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                let val = if self.gpu_service_ctrl {
                    unsafe {
                        handle_gpu_svc_send(&self.mem, cr3, self.regs.rbx, self.regs.rcx as usize)
                    }
                    .unwrap_or(u64::MAX)
                } else {
                    u64::MAX
                };
                unsafe {
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_GPU_SVC_RECV => {
                let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                let val = if self.gpu_service_ctrl {
                    unsafe {
                        handle_gpu_svc_recv(
                            &self.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                            self.regs.rdx,
                        )
                    }
                    .unwrap_or(u64::MAX)
                } else {
                    u64::MAX
                };
                unsafe {
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_OPEN_INBOX_POLL => {
                let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                let val = if let Some(Window::Application(id, ..)) = self.window {
                    self.ensure_user_writable(
                        cr3,
                        self.regs.rbx,
                        (self.regs.rcx as usize).min(256),
                    );
                    unsafe {
                        handle_open_inbox_poll(
                            id,
                            &self.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                            self.regs.rdx,
                        )
                    }
                    .unwrap_or(u64::MAX)
                } else {
                    u64::MAX
                };
                unsafe {
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_OPEN_INBOX_READ => {
                let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                let val = if let Some(Window::Application(id, ..)) = self.window {
                    if self.regs.rcx != u64::MAX {
                        self.ensure_user_writable(
                            cr3,
                            self.regs.rbx,
                            (self.regs.rdx as usize).min(65_536),
                        );
                    }
                    unsafe {
                        handle_open_inbox_read(
                            id,
                            &self.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx,
                            self.regs.rdx,
                        )
                    }
                    .unwrap_or(u64::MAX)
                } else {
                    u64::MAX
                };
                unsafe {
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_CLIPBOARD_PUT => {
                let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                let val = if let Some(Window::Application(id, ..)) = self.window {
                    unsafe {
                        handle_clipboard_put(
                            id,
                            &self.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx as usize,
                        )
                    }
                    .unwrap_or(u64::MAX)
                } else {
                    u64::MAX
                };
                unsafe {
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_CLIPBOARD_POLL => {
                let val = if let Some(Window::Application(id, ..)) = self.window {
                    handle_clipboard_poll(id)
                } else {
                    0
                };
                unsafe {
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_CLIPBOARD_GET => {
                let cr3 = unsafe { rd_u64(v, SAVE_CR3) };
                let val = if let Some(Window::Application(id, ..)) = self.window {
                    if self.regs.rcx != u64::MAX {
                        self.ensure_user_writable(
                            cr3,
                            self.regs.rbx,
                            (self.regs.rdx as usize).min(65_536),
                        );
                    }
                    unsafe {
                        handle_clipboard_get(
                            id,
                            &self.mem,
                            cr3,
                            self.regs.rbx,
                            self.regs.rcx,
                            self.regs.rdx,
                        )
                    }
                    .unwrap_or(u64::MAX)
                } else {
                    u64::MAX
                };
                unsafe {
                    wr_u64(v, SAVE_RAX, val);
                    wr_u64(v, SAVE_RIP, next_pc);
                }
            }
            HC_WINDOW_PRESENT
            | HC_CANCEL_ON_UNMAP
            | HC_CANCEL_ON_DISPLAY
            | HC_WINDOW_MARK
            | HC_WINDOW_POLL_EVENT
            | HC_SURFACE_META
            | HC_WINDOW_META_V2
            | HC_WINDOW_POLL_V2
            | HC_WINDOW_PRESENT_V2
            | HC_VENUS_PRESENT
            | HC_WINDOW_PRESENT_GVA
            | HC_WINDOW_XRGB_GVA => return self.handle_vmmcall_window(hc, next_pc),
            cranos_runtime::vm_snapshot::HC_SNAPSHOT_POLL => {
                self.handle_vmmcall_snapshot_poll(next_pc);
            }
            cranos_runtime::vm_snapshot::HC_SNAPSHOT_READY => {
                return self.handle_vmmcall_snapshot_ready(next_pc);
            }
            HC_SHUTDOWN => {
                self.shutdown = Some(self.regs.rbx);
                unsafe { wr_u64(v, SAVE_RIP, next_pc) };
                return StepOutcome::Exit;
            }
            _ => return StepOutcome::Exit,
        }
        StepOutcome::Continue
    }
}
